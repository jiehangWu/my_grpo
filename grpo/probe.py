"""Exploration probe: sample K completions per prompt at T=1 (same sampler as training)
and measure success rate and how many *distinct* commands the model produces.

    uv run python grpo/probe.py                                 # base model
    uv run python grpo/probe.py --adapter runs/my-grpo/adapter.pt
"""

import argparse
import collections
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from reward import execution_reward, extract_command  # noqa: E402
from tasks import make_tasks  # noqa: E402
from train import CHAT_KW, DEVICE, load_model, to_prompt  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--adapter", default=None)
p.add_argument("--k", type=int, default=16)
p.add_argument("--per-kind", type=int, default=3)
a = p.parse_args()

tok, model = load_model(a.adapter)
model.eval()
tasks = make_tasks(12 * a.per_kind, seed=12345)  # same held-out pool as eval

stats = collections.defaultdict(lambda: dict(ok=0, n=0, distinct=[], dead=0))
torch.manual_seed(0)
for t in tasks:
    text = tok.apply_chat_template(to_prompt(t), tokenize=False, add_generation_prompt=True, **CHAT_KW)
    enc = tok([text], return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                             max_new_tokens=64, num_return_sequences=a.k, pad_token_id=tok.pad_token_id)
    comps = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    r = execution_reward(None, comps, [t["setup"]] * a.k, [t["check"]] * a.k)
    s = stats[t["kind"]]
    s["ok"] += sum(r)
    s["n"] += a.k
    s["distinct"].append(len({extract_command(c) for c in comps}))
    s["dead"] += sum(r) in (0, a.k)
    if t["kind"] in ("seq", "uppercase") and s["distinct"] and len(s["distinct"]) == 1:
        top = collections.Counter(extract_command(c) for c in comps).most_common(3)
        print(f"  [{t['kind']}] most common samples: {[(c[:60], n) for c, n in top]}")

print(f"\n=== {a.adapter or 'base model'}  (K={a.k} samples/prompt at T=1.0)")
print(f"{'kind':<18} {'sample success':>14} {'distinct cmds/prompt':>21} {'dead groups':>12}")
tot_ok = tot_n = 0
for k, s in sorted(stats.items()):
    tot_ok += s["ok"]
    tot_n += s["n"]
    print(f"{k:<18} {s['ok'] / s['n']:>14.0%} {sum(s['distinct']) / len(s['distinct']):>21.1f} "
          f"{s['dead']:>9}/{len(s['distinct'])}")
print(f"{'ALL':<18} {tot_ok / tot_n:>14.0%}")
