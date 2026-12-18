"""A from-scratch LoRA implementation in plain PyTorch.

    y = W x + (alpha / r) * B (A (dropout(x)))

W is frozen; only A [r, d_in] and B [d_out, r] are trained.
B starts at zero, so at step 0 the wrapped model is *identical* to the base model.
"""

import math
from contextlib import contextmanager

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.r, self.alpha, self.scaling = r, alpha, alpha / r
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # same init as nn.Linear / PEFT
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.merged:
            return y
        # Two skinny matmuls: x @ A^T -> [.., r], then @ B^T -> [.., d_out]. Never materialize B@A.
        return y + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling

    @torch.no_grad()
    def merge(self):
        """Fold the update into W for zero-overhead inference: W <- W + (alpha/r) B A."""
        if not self.merged:
            self.base.weight += (self.lora_B @ self.lora_A) * self.scaling
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= (self.lora_B @ self.lora_A) * self.scaling
            self.merged = False

    def extra_repr(self) -> str:
        return f"r={self.r}, alpha={self.alpha}, in={self.base.in_features}, out={self.base.out_features}"


DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def apply_lora(model: nn.Module, targets=DEFAULT_TARGETS, r=16, alpha=32.0, dropout=0.0) -> nn.Module:
    """Freeze every parameter, then swap each targeted nn.Linear for a LoRALinear (in place)."""
    for p in model.parameters():
        p.requires_grad_(False)
    to_wrap = [(name, mod) for name, mod in model.named_modules()
               if isinstance(mod, nn.Linear) and name.split(".")[-1] in targets]
    for name, mod in to_wrap:
        parent_name, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child, LoRALinear(mod, r, alpha, dropout))
    return model


def lora_modules(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Just the adapter: a few MB instead of the full model."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}


def load_lora_state_dict(model: nn.Module, sd: dict[str, torch.Tensor]):
    missing = set(sd) - set(model.state_dict())
    assert not missing, f"adapter keys not in model: {sorted(missing)[:3]}..."
    model.load_state_dict(sd, strict=False)


def merge_lora(model: nn.Module):
    for m in lora_modules(model):
        m.merge()


@contextmanager
def lora_disabled(model: nn.Module):
    """Temporarily turn the adapter off -> the frozen base model. Handy as a free
    reference policy for a KL penalty: no second copy of the weights needed."""
    mods = lora_modules(model)
    assert not any(m.merged for m in mods), "can't disable a merged adapter"
    saved = [m.scaling for m in mods]
    for m in mods:
        m.scaling = 0.0
    try:
        yield model
    finally:
        for m, s in zip(mods, saved):
            m.scaling = s


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
