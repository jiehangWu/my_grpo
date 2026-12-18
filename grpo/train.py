"""GRPO on tiny shell tasks with TRL + PyTorch (MPS on Apple Silicon).

    uv run python grpo/train.py eval                          # baseline
    uv run python grpo/train.py train --max-steps 100         # GRPO + LoRA
    uv run python grpo/train.py eval --adapter runs/grpo-qwen3-0.6b
"""

import argparse
import collections
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from reward import execution_reward, extract_command, format_reward  # noqa: E402
from tasks import make_tasks  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
SYSTEM = ("You are a Linux shell expert. Reply with a single bash command, on one line, "
          "that accomplishes the task.")
CHAT_KW = {"enable_thinking": False}  # Qwen3: skip <think> reasoning -> short, fast completions
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def to_prompt(task):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["instruction"]}]


def load_model(adapter: str | None = None):
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    if adapter and adapter.endswith(".pt"):  # our own LoRA (my_grpo.py)
        from lora import apply_lora, load_lora_state_dict
        ckpt = torch.load(adapter)
        apply_lora(model, **ckpt["lora_config"])
        load_lora_state_dict(model, ckpt["state_dict"])
    elif adapter:  # PEFT adapter directory (TRL path)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.to(DEVICE)


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(adapter: str | None, n: int, batch_size: int = 16, show: int = 8):
    tok, model = load_model(adapter)
    model.eval()
    tasks = make_tasks(n, seed=12345)  # held-out: different seed from training
    completions = []
    for i in range(0, n, batch_size):
        batch = tasks[i:i + batch_size]
        texts = [tok.apply_chat_template(to_prompt(t), tokenize=False, add_generation_prompt=True, **CHAT_KW)
                 for t in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(DEVICE)
        out = model.generate(**enc, max_new_tokens=64, do_sample=False)
        completions += tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)

    exe = execution_reward(None, completions, [t["setup"] for t in tasks], [t["check"] for t in tasks])
    fmt = format_reward(None, completions)

    by_kind = collections.defaultdict(list)
    for t, e in zip(tasks, exe):
        by_kind[t["kind"]].append(e)
    label = adapter or "base model"
    print(f"\n=== {label}: success {sum(exe) / n:.1%}  |  clean format {sum(fmt) / n:.1%}  (n={n}, greedy)")
    for k, v in sorted(by_kind.items()):
        print(f"  {k:<18} {sum(v):.0f}/{len(v)}")
    print("\nSample completions:")
    for t, c, e in list(zip(tasks, completions, exe))[:show]:
        print(f"  [{'PASS' if e else 'FAIL'}] {t['instruction']}\n         -> {c.strip()!r}")
        if c.strip() != extract_command(c):
            print(f"         (extracted: {extract_command(c)!r})")


# ----------------------------------------------------------------------------- train
def train(args):
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    tasks = make_tasks(args.n_train, seed=0)
    ds = Dataset.from_list([{"prompt": to_prompt(t), "setup": t["setup"], "check": t["check"]} for t in tasks])

    tok, model = load_model()
    config = GRPOConfig(
        output_dir=args.out,
        # --- GRPO core ---
        num_generations=8,                 # group size K: 8 attempts per prompt
        per_device_train_batch_size=16,    # completions per step -> 16 / 8 = 2 prompts per step
        max_completion_length=64,
        temperature=1.0,                   # sampling diversity is what makes advantages non-zero
        beta=0.0,                          # no KL-to-reference penalty (TRL default)
        reward_weights=[1.0, 0.2],         # execution matters most; format is a nudge
        chat_template_kwargs=CHAT_KW,
        # --- optimization ---
        learning_rate=args.lr,
        max_steps=args.max_steps,
        warmup_steps=5,
        bf16=False,
        # --- logging ---
        logging_steps=5,
        log_completions=True,
        num_completions_to_print=2,
        save_steps=50,
        report_to="none",
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[execution_reward, format_reward],
                          args=config, train_dataset=ds, peft_config=lora)
    t0 = time.time()
    trainer.train()
    trainer.save_model(args.out)
    print(f"\nSaved LoRA adapter to {args.out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "eval"])
    p.add_argument("--adapter", default=None, help="LoRA adapter dir to evaluate")
    p.add_argument("--n-eval", type=int, default=48)
    p.add_argument("--n-train", type=int, default=240)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--out", default="runs/grpo-qwen3-0.6b")
    a = p.parse_args()
    evaluate(a.adapter, a.n_eval) if a.mode == "eval" else train(a)
