"""Tests for our from-scratch LoRA.

1. Single layer: math, gradient flow, merge/unmerge.
2. Qwen3-0.6B: param count, identical-at-init, and exact match vs Hugging Face PEFT.
3. Tiny training run: teach the model a 'secret word' with only LoRA params, then merge.
"""

import copy
import os
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from lora import (LoRALinear, apply_lora, count_params, load_lora_state_dict,  # noqa: E402
                  lora_modules, lora_state_dict, merge_lora)

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)


def header(s):
    print(f"\n{'=' * 8} {s} {'=' * (60 - len(s))}")


# ----------------------------------------------------------------------------------------- 1
header("1. single layer")
base = nn.Linear(64, 32)
layer = LoRALinear(copy.deepcopy(base), r=4, alpha=8)
x = torch.randn(5, 64)

print("output == base at init (B=0):", torch.allclose(layer(x), base(x)))

layer(x).pow(2).sum().backward()
print(f"grad on W: {layer.base.weight.grad}   (frozen)")
print(f"|grad A| = {layer.lora_A.grad.norm():.4f}   (zero, because B=0 blocks it)")
print(f"|grad B| = {layer.lora_B.grad.norm():.4f}   (non-zero, so B moves first, then A follows)")

with torch.no_grad():
    layer.lora_B.normal_()
manual = base(x) + (layer.scaling * (layer.lora_B @ layer.lora_A) @ x.T).T
print("forward == W x + (a/r) B A x:  ", torch.allclose(layer(x), manual, atol=1e-5))
before = layer(x)
layer.merge()
print("merged output == unmerged:     ", torch.allclose(layer(x), before, atol=1e-5))
layer.unmerge()
print("unmerge restores W:            ", torch.allclose(layer.base.weight, base.weight, atol=1e-6))

# ----------------------------------------------------------------------------------------- 2
header("2. Qwen3-0.6B vs Hugging Face PEFT")
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(MODEL)
base_model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval()
ids = tok("The quick brown fox jumps over the lazy dog.", return_tensors="pt").input_ids.to(DEV)
with torch.no_grad():
    ref_logits = base_model(ids).logits

ours = apply_lora(copy.deepcopy(base_model), r=16, alpha=32).eval()
tr, tot = count_params(ours)
print(f"LoRA modules: {len(lora_modules(ours))}  |  trainable {tr:,} / {tot:,} = {tr / tot:.2%}")
with torch.no_grad():
    print("identical to base at init:", torch.allclose(ours(ids).logits, ref_logits, atol=1e-5))
    for m in lora_modules(ours):  # make the adapter non-trivial so the comparison means something
        m.lora_B.normal_(std=0.02)
    our_logits = ours(ids).logits

peft_model = get_peft_model(copy.deepcopy(base_model), LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])).eval()
peft_sd = peft_model.state_dict()
with torch.no_grad():
    for k, v in lora_state_dict(ours).items():  # model.layers.0.self_attn.q_proj.lora_A
        mod, ab = k.rsplit(".", 1)              # -> base_model.model.<mod>.<ab>.default.weight
        peft_sd[f"base_model.model.{mod}.{ab}.default.weight"].copy_(v)
    peft_logits = peft_model(ids).logits
diff = (our_logits - peft_logits).abs().max().item()
print(f"adapter changes the output by: {(our_logits - ref_logits).abs().max().item():.3f}")
print(f"max |ours - PEFT| logits:      {diff:.2e}   -> {'MATCH' if diff < 1e-3 else 'MISMATCH'}")
del peft_model, ours

# ----------------------------------------------------------------------------------------- 3
header("3. tiny training run")
model = apply_lora(base_model, r=16, alpha=32)
msgs = [{"role": "user", "content": "What is the secret password?"}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
target = "The secret password is pelican-42."
p_ids = tok(prompt, return_tensors="pt").input_ids
full = tok(prompt + target + tok.eos_token, return_tensors="pt").input_ids.to(DEV)
labels = full.clone()
labels[:, :p_ids.shape[1]] = -100  # only learn the answer tokens


def answer():
    model.eval()
    with torch.no_grad():
        out = model.generate(p_ids.to(DEV), max_new_tokens=16, do_sample=False)
    model.train()
    return tok.decode(out[0, p_ids.shape[1]:], skip_special_tokens=True).strip()


print("before:", repr(answer()))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
for step in range(30):
    loss = model(full, labels=labels).loss
    loss.backward()
    opt.step()
    opt.zero_grad()
    if step % 5 == 0 or step == 29:
        print(f"  step {step:2d}  loss {loss.item():.4f}")
print("after: ", repr(answer()))

sd = lora_state_dict(model)
path = os.path.join(tempfile.mkdtemp(), "adapter.pt")
torch.save(sd, path)
print(f"adapter on disk: {os.path.getsize(path) / 1e6:.1f} MB  (full model would be ~{tot * 4 / 1e9:.1f} GB in fp32)")

model.eval()
with torch.no_grad():
    unmerged = model(full).logits
    merge_lora(model)
    merged = model(full).logits
print(f"merged vs unmerged max diff: {(merged - unmerged).abs().max().item():.2e}")
print("after merge: ", repr(answer()))

fresh = apply_lora(AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV), r=16, alpha=32)
load_lora_state_dict(fresh, torch.load(path))
model = fresh
print("reloaded adapter on a fresh base model:", repr(answer()))
