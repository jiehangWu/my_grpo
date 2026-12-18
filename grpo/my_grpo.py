"""GRPO from scratch: plain PyTorch + our own LoRA. No TRL, no PEFT.

    uv run python grpo/my_grpo.py --steps 10            # smoke test
    uv run python grpo/my_grpo.py --steps 150           # real run
    uv run python grpo/train.py eval --adapter runs/my-grpo/adapter.pt

One GRPO step:
  1. rollout   - sample K completions for each of P prompts from the *current* policy
  2. reward    - execute each completion in a fresh Docker container (+ small format bonus)
  3. advantage - normalize rewards within each group of K:  A = (r - mean) / (std + eps)
  4. loss      - clipped policy-gradient on completion tokens (PPO-style ratio), optional KL
  5. update    - AdamW on the LoRA parameters only
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from lora import apply_lora, count_params, lora_disabled, lora_state_dict  # noqa: E402
from reward import execution_reward, format_reward  # noqa: E402
from tasks import make_tasks  # noqa: E402
from train import CHAT_KW, MODEL, to_prompt  # noqa: E402  (same prompt format as eval)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# ------------------------------------------------------------------------------------------ 1
@torch.no_grad()
def rollout(model, tok, tasks, k, max_new, temperature):
    """Returns prompt ids/mask (each row repeated k times), completion ids/mask, decoded text."""
    texts = [tok.apply_chat_template(to_prompt(t), tokenize=False, add_generation_prompt=True, **CHAT_KW)
             for t in tasks]
    enc = tok(texts, return_tensors="pt", padding=True).to(DEVICE)  # left-padded
    model.eval()
    out = model.generate(
        **enc, do_sample=True, temperature=temperature,
        top_k=0, top_p=1.0,           # sample from the *full* distribution: must match the logprobs we train on
        max_new_tokens=max_new, num_return_sequences=k,  # rows: p0,p0,..(k),p1,p1,..
        pad_token_id=tok.pad_token_id,
    )
    prompt_ids = enc.input_ids.repeat_interleave(k, dim=0)
    prompt_mask = enc.attention_mask.repeat_interleave(k, dim=0)
    comp_ids = out[:, prompt_ids.shape[1]:]

    # completion mask: 1 up to and including the first EOS, 0 afterwards (padding)
    eos = model.generation_config.eos_token_id
    eos = torch.tensor(eos if isinstance(eos, list) else [eos], device=DEVICE)
    is_eos = torch.isin(comp_ids, eos)
    first_eos = torch.where(is_eos.any(1), is_eos.int().argmax(1), comp_ids.shape[1])
    comp_mask = (torch.arange(comp_ids.shape[1], device=DEVICE)[None] <= first_eos[:, None]).long()

    texts = tok.batch_decode(comp_ids, skip_special_tokens=True)
    return prompt_ids, prompt_mask, comp_ids, comp_mask, texts


# ------------------------------------------------------------------------------------------ 2
def compute_rewards(tasks, k, texts, format_weight):
    setups = [t["setup"] for t in tasks for _ in range(k)]
    checks = [t["check"] for t in tasks for _ in range(k)]
    exe = torch.tensor(execution_reward(None, texts, setups, checks))
    fmt = torch.tensor(format_reward(None, texts))
    return exe + format_weight * fmt, exe, fmt


# ------------------------------------------------------------------------------------------ 3
def group_advantages(rewards, k, eps=1e-4):
    r = rewards.view(-1, k)                       # [P, K]
    mean, std = r.mean(1, keepdim=True), r.std(1, keepdim=True)
    return ((r - mean) / (std + eps)).view(-1), std.view(-1)


# ------------------------------------------------------------------------------------------ 4
def token_logprobs(model, prompt_ids, prompt_mask, comp_ids, comp_mask, temperature):
    """log pi(token_t | prefix) for every completion token. Shape [B, C]."""
    ids = torch.cat([prompt_ids, comp_ids], 1)
    attn = torch.cat([prompt_mask, comp_mask], 1)
    pos = (attn.cumsum(-1) - 1).clamp(min=0)     # correct positions despite left padding
    C = comp_ids.shape[1]
    # logits_to_keep: only run the LM head (151k vocab!) on the last C+1 positions
    logits = model(input_ids=ids, attention_mask=attn, position_ids=pos, logits_to_keep=C + 1).logits
    logits = logits[:, :-1] / temperature          # position t predicts token t+1
    return torch.gather(F.log_softmax(logits.float(), -1), 2, comp_ids.unsqueeze(-1)).squeeze(-1)


def grpo_loss(logp, old_logp, ref_logp, adv, mask, n_tokens, clip_eps, beta):
    """Clipped surrogate, token-level averaged over the whole batch (DAPO-style normalization)."""
    ratio = torch.exp(logp - old_logp)            # == 1 on the first inner step, but gradient is not zero
    a = adv.unsqueeze(1)
    per_token = -torch.min(ratio * a, ratio.clamp(1 - clip_eps, 1 + clip_eps) * a)
    kl = torch.zeros_like(per_token)
    if beta > 0:                                   # k3 estimator of KL(pi || pi_ref), always >= 0
        d = ref_logp - logp
        kl = torch.exp(d) - d - 1
        per_token = per_token + beta * kl
    loss = (per_token * mask).sum() / n_tokens
    clipped = ((ratio - 1).abs() > clip_eps).float()
    return loss, (kl * mask).sum() / n_tokens, (clipped * mask).sum() / n_tokens


# ------------------------------------------------------------------------------------------ 5
def main(a):
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEVICE)
    lora_cfg = dict(r=a.rank, alpha=a.alpha)
    apply_lora(model, **lora_cfg)
    model.gradient_checkpointing_enable() if a.grad_ckpt else None
    params = [p for p in model.parameters() if p.requires_grad]
    tr, tot = count_params(model)
    print(f"policy: {MODEL} + LoRA r={a.rank}  trainable {tr:,}/{tot:,} ({tr / tot:.2%})  device={DEVICE}")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))

    tasks = make_tasks(a.n_train, seed=0)
    order = []
    log_f = open(out_dir / "log.jsonl", "w")

    for step in range(1, a.steps + 1):
        t0 = time.time()
        if len(order) < a.prompts:
            order += random.sample(range(len(tasks)), len(tasks))
        batch = [tasks[order.pop()] for _ in range(a.prompts)]

        # 1-3: rollout, reward, advantage
        p_ids, p_mask, c_ids, c_mask, texts = rollout(model, tok, batch, a.k, a.max_new, a.temperature)
        t_gen = time.time()
        rewards, exe, fmt = compute_rewards(batch, a.k, texts, a.format_weight)
        adv, grp_std = group_advantages(rewards, a.k)
        adv = adv.to(DEVICE)
        t_rew = time.time()

        B = p_ids.shape[0]
        n_tokens = c_mask.sum()
        mbs = [slice(i, i + a.micro_batch) for i in range(0, B, a.micro_batch)]

        # old / reference logprobs (only needed when they differ from the live ones)
        with torch.no_grad():
            old = ([token_logprobs(model, p_ids[s], p_mask[s], c_ids[s], c_mask[s], a.temperature) for s in mbs]
                   if a.inner_steps > 1 else None)
            ref = None
            if a.beta > 0:
                with lora_disabled(model):
                    ref = [token_logprobs(model, p_ids[s], p_mask[s], c_ids[s], c_mask[s], a.temperature)
                           for s in mbs]

        # 4-5: policy update (mu inner steps over the same rollouts; mu=1 is pure on-policy)
        model.train()
        for _ in range(a.inner_steps):
            stats = dict(loss=0.0, kl=0.0, clip=0.0)
            for i, s in enumerate(mbs):
                logp = token_logprobs(model, p_ids[s], p_mask[s], c_ids[s], c_mask[s], a.temperature)
                old_logp = old[i] if old is not None else logp.detach()
                ref_logp = ref[i] if ref is not None else None
                loss, kl, clip = grpo_loss(logp, old_logp, ref_logp, adv[s], c_mask[s], n_tokens,
                                           a.clip_eps, a.beta)
                loss.backward()  # micro-batch losses are pre-divided by n_tokens -> grads sum correctly
                for key, v in zip(stats, (loss, kl, clip)):
                    stats[key] += v.item()
            gnorm = torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()

        rec = dict(step=step, reward=rewards.mean().item(), success=exe.mean().item(), format=fmt.mean().item(),
                   reward_std=grp_std.mean().item(), zero_std_groups=(grp_std < 1e-6).float().mean().item(),
                   comp_len=c_mask.sum(1).float().mean().item(), grad_norm=gnorm, lr=sched.get_last_lr()[0],
                   t_gen=t_gen - t0, t_reward=t_rew - t_gen, t_update=time.time() - t_rew, **stats)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(f"step {step:4d} | reward {rec['reward']:.3f} success {rec['success']:.2f} fmt {rec['format']:.2f} "
              f"| std {rec['reward_std']:.2f} dead {rec['zero_std_groups']:.2f} | len {rec['comp_len']:.0f} "
              f"| loss {rec['loss']:+.4f} gnorm {gnorm:.2f} | gen {rec['t_gen']:.1f}s rew {rec['t_reward']:.1f}s "
              f"upd {rec['t_update']:.1f}s", flush=True)
        if step % a.show_every == 0:
            g = 0  # show the best and worst attempt of the first group
            r = rewards[:a.k]
            print(f"   task: {batch[g]['instruction']}")
            print(f"   best  ({r.max():.1f}): {texts[int(r.argmax())].strip()!r}")
            print(f"   worst ({r.min():.1f}): {texts[int(r.argmin())].strip()!r}")
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"lora_config": lora_cfg, "state_dict": lora_state_dict(model)}, out_dir / "adapter.pt")

    print(f"\nsaved adapter -> {out_dir / 'adapter.pt'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--prompts", type=int, default=2, help="P: prompts per step")
    p.add_argument("--k", type=int, default=8, help="K: completions per prompt (group size)")
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--beta", type=float, default=0.0, help="KL penalty to the base model (0 = off)")
    p.add_argument("--inner-steps", type=int, default=1, help="mu: gradient steps per rollout batch")
    p.add_argument("--format-weight", type=float, default=0.2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--n-train", type=int, default=240)
    p.add_argument("--show-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/my-grpo")
    main(p.parse_args())
