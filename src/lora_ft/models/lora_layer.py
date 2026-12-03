"""Hand-written PyTorch LoRA linear layer and injection utilities (Requirement R6).

Implements low-rank adaptation on top of a frozen ``nn.Linear``:

    y = W_0 x + b_0 + (alpha / r) * B(A(dropout(x)))

where ``W_0`` and ``b_0`` remain frozen, ``A`` is initialized with Kaiming uniform
weights, and ``B`` is initialized to zero so that ``Delta W = B A = 0`` at step 0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen ``nn.Linear`` layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base_layer).__name__}")
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        if lora_alpha <= 0:
            raise ValueError(f"lora_alpha must be positive, got {lora_alpha}")
        if not 0.0 <= lora_dropout < 1.0:
            raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.lora_alpha = float(lora_alpha)
        self.scaling = float(lora_alpha) / float(r)
        self.merged = False

        # Freeze base weights and optional bias so only A and B receive gradients.
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        device = self.base_layer.weight.device
        dtype = self.base_layer.weight.dtype

        self.lora_dropout: nn.Module = (
            nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        )
        self.lora_A = nn.Linear(self.in_features, r, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(r, self.out_features, bias=False, device=device, dtype=dtype)

        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        """Initialize A with Kaiming uniform (matches PEFT) and B with zeros."""
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    @torch.no_grad()
    def delta_weight(self) -> torch.Tensor:
        """Return effective low-rank weight update ``(alpha / r) * (B @ A)``."""
        delta = (self.lora_B.weight.float() @ self.lora_A.weight.float()) * self.scaling
        return delta.to(dtype=self.base_layer.weight.dtype)

    @torch.no_grad()
    def merge(self) -> None:
        """Fold the low-rank adapter update into the frozen base weight."""
        if self.merged:
            return
        self.base_layer.weight.data.add_(self.delta_weight())
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Subtract the folded adapter update from the base weight."""
        if not self.merged:
            return
        self.base_layer.weight.data.sub_(self.delta_weight())
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out: torch.Tensor = self.base_layer(x)
        if self.merged:
            return base_out
        lora_in = self.lora_dropout(x.to(dtype=self.lora_A.weight.dtype))
        lora_out: torch.Tensor = self.lora_B(self.lora_A(lora_in)) * self.scaling
        return base_out + lora_out.to(dtype=base_out.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, lora_alpha={self.lora_alpha}, scaling={self.scaling:.4g}, "
            f"merged={self.merged}"
        )


def inject_lora(
    model: nn.Module,
    target_modules: Sequence[str],
    *,
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
) -> list[str]:
    """Freeze ``model`` and wrap matching ``nn.Linear`` layers with ``LoRALinear``."""
    target_set = set(target_modules)
    if not target_set:
        raise ValueError("target_modules must be non-empty")

    for param in model.parameters():
        param.requires_grad_(False)

    matches: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            continue
        if isinstance(module, nn.Linear):
            leaf_name = full_name.rsplit(".", maxsplit=1)[-1]
            if leaf_name in target_set or full_name in target_set:
                parent_name = full_name.rsplit(".", maxsplit=1)[0] if "." in full_name else ""
                parent = model.get_submodule(parent_name) if parent_name else model
                matches.append((parent, leaf_name, full_name, module))

    if not matches:
        raise ValueError(f"No nn.Linear modules matched target_modules={sorted(target_set)}")

    replaced: list[str] = []
    for parent, leaf_name, full_name, linear in matches:
        wrapped = LoRALinear(
            linear,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        setattr(parent, leaf_name, wrapped)
        replaced.append(full_name)
    return replaced


def merge_all_lora(model: nn.Module) -> int:
    """Merge every ``LoRALinear`` inside ``model``. Returns count of merged modules."""
    count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
            count += 1
    return count


def unmerge_all_lora(model: nn.Module) -> int:
    """Unmerge every ``LoRALinear`` inside ``model``. Returns count of unmerged modules."""
    count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()
            count += 1
    return count


def count_parameters(model: nn.Module) -> dict[str, int | float]:
    """Count total and trainable parameters in ``model``."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = (100.0 * trainable_params / total_params) if total_params > 0 else 0.0
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(trainable_pct, 4),
    }
