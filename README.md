# my_grpo

GRPO and LoRA written from scratch in plain PyTorch, used to train a small LLM (Qwen3-0.6B) to write
shell commands on a MacBook (Apple Silicon, MPS). Every rollout is graded by **executing it in a throwaway
Docker container**, the same way [Harbor](https://github.com/laude-institute/harbor) grades agent trials.

**Result:** 150 GRPO steps (about 15 min on an M-series laptop) took held-out success from **35.4% → 79.2%**.

| task type | base | after GRPO |
|---|---|---|
| sort / head / count_lines / count_files | 0/4 each | 4/4 each |
| write_text | 2/4 | 4/4 |
| replace | 3/4 | 4/4 |
| copy_into_new_dir | 0/4 | 2/4 |
| seq, uppercase | 0/4 | 0/4 (entropy collapse / never explored) |
| **all (n=48, greedy)** | **35.4%** | **79.2%** |

## What's here

```
grpo/
  my_grpo.py       GRPO trainer from scratch: rollout -> Docker reward -> group advantage -> clipped PG loss
  lora.py          LoRA from scratch (LoRALinear, apply/merge/save/load, lora_disabled() as free ref model)
  test_lora.py     verifies our LoRA matches Hugging Face PEFT bit-for-bit, + a tiny fine-tune
  tasks.py         12 templated shell tasks, each = instruction + setup + bash verifier
  reward.py        execution reward (fresh ubuntu container, no network) + format reward
  oracle_check.py  sanity check: known-good commands score 1, a no-op scores 0
  probe.py         exploration probe: sample success + distinct answers per prompt
  train.py         greedy eval (+ an equivalent TRL GRPOTrainer baseline)
tasks/hello-world/ a minimal Harbor task (instruction, Dockerfile, pytest verifier, oracle solution)
runs/*/log.jsonl   per-step training metrics
```

## Quickstart

Requirements: macOS on Apple Silicon (or any machine with CUDA/CPU), [uv](https://docs.astral.sh/uv/), and
a Docker daemon (for example `brew install colima docker && colima start`).

```bash
uv sync
docker pull ubuntu:24.04

uv run python grpo/oracle_check.py                 # reward sanity check (want 24/24 and 0/24)
uv run python grpo/test_lora.py                    # our LoRA vs PEFT
uv run python grpo/train.py eval                   # baseline
uv run python grpo/my_grpo.py --steps 150 --prompts 4
uv run python grpo/train.py eval --adapter runs/my-grpo/adapter.pt
```

## How one GRPO step works

1. **Rollout:** sample K=8 completions for each of P prompts from the current policy (`top_k=0, top_p=1`, so
   the samples match the log-probs we train on).
2. **Reward:** run each command in a fresh container (`--network none`, 256 MB, 5 s timeout), then the task's
   verifier. Execution reward is 1/0, plus 0.2 × format reward for a bare one-line command.
3. **Advantage:** normalize within each group: `A = (r - mean) / (std + eps)`. No value network.
4. **Loss:** clipped ratio objective on completion tokens, averaged per token over the batch (DAPO-style),
   optional k3 KL to the base model (the adapter switched off, so no second model copy is needed).
5. **Update:** AdamW on LoRA params only (10M of 606M = 1.67%).

## Lessons from the run

- **Entropy collapse:** by step 40 about 90% of groups had identical rewards, so zero advantage and zero
  gradient. Distinct answers per prompt dropped from about 10 to about 1.
- **RL can't reinforce what it never samples:** `uppercase` had 0/48 base-model successes, so it never
  improved. `seq` started at 2% and was crowded out by a habit learned on other tasks (`| tee -a`).
- **The policy optimizes the verifier, not the intent:** it learned `mkdir d | cp ...` (a race condition),
  `>>` instead of `>`, and `grep -c py` instead of matching `*.py`, all of which pass the current checks.

## Next ideas

DAPO-style dynamic sampling, larger groups (K=16), Clip-Higher with more than one inner step, stricter verifiers,
and running the trained model as a multi-turn agent in Harbor.
