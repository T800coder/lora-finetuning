"""Unit and PEFT-parity tests for hand-written PyTorch LoRA layer (Requirement R6)."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from lora_ft.models.lora_layer import (
    LoRALinear,
    count_parameters,
    inject_lora,
    merge_all_lora,
    unmerge_all_lora,
)


class _TinyAttentionBlock(nn.Module):
    """Minimal multi-projection block mimicking Transformer attention/MLP layers."""

    def __init__(self, d_model: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # Simple residual non-linear combination for gradient flow tests
        return self.o_proj(torch.tanh(q + k) * v)


def test_lora_zero_init_is_exact_identity() -> None:
    torch.manual_seed(0)
    base = nn.Linear(12, 8, bias=True)
    base_copy = copy.deepcopy(base)
    lora = LoRALinear(base, r=4, lora_alpha=16.0, lora_dropout=0.0)

    x = torch.randn(5, 12)
    torch.testing.assert_close(lora(x), base_copy(x), atol=0.0, rtol=0.0)
    assert torch.count_nonzero(lora.delta_weight()).item() == 0


def test_lora_reference_math_and_gradients() -> None:
    torch.manual_seed(7)
    base = nn.Linear(10, 6, bias=True)
    w0 = base.weight.detach().clone()
    b0 = base.bias.detach().clone()

    lora = LoRALinear(base, r=4, lora_alpha=12.0, lora_dropout=0.0)
    with torch.no_grad():
        lora.lora_A.weight.normal_(mean=0.0, std=0.2)
        lora.lora_B.weight.normal_(mean=0.0, std=0.2)

    x = torch.randn(3, 5, 10, requires_grad=True)
    y = lora(x)

    # Closed-form math: y = x W0^T + b0 + (alpha / r) * ((x A^T) B^T)
    A = lora.lora_A.weight
    B = lora.lora_B.weight
    scaling = 12.0 / 4.0
    y_ref = x @ w0.T + b0 + scaling * ((x @ A.T) @ B.T)
    torch.testing.assert_close(y, y_ref, atol=1e-6, rtol=1e-5)

    loss = (y**2).sum()
    loss.backward()

    assert lora.base_layer.weight.grad is None
    assert lora.base_layer.bias is not None and lora.base_layer.bias.grad is None
    assert lora.lora_A.weight.grad is not None
    assert lora.lora_B.weight.grad is not None

    # Analytical gradients for L = sum(y^2): dL/dy = 2 * y_ref
    dy = 2.0 * y_ref.detach()
    x_det = x.detach().reshape(-1, 10)
    dy_flat = dy.reshape(-1, 6)
    h = x_det @ A.detach().T  # (N, r)
    expected_dB = scaling * (dy_flat.T @ h)
    expected_dA = scaling * ((B.detach().T @ dy_flat.T) @ x_det)

    torch.testing.assert_close(lora.lora_B.weight.grad, expected_dB, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(lora.lora_A.weight.grad, expected_dA, atol=1e-5, rtol=1e-4)


def test_lora_merge_unmerge_roundtrip() -> None:
    torch.manual_seed(11)
    base = nn.Linear(8, 12, bias=True)
    w0 = base.weight.detach().clone()
    lora = LoRALinear(base, r=4, lora_alpha=8.0, lora_dropout=0.0)
    with torch.no_grad():
        lora.lora_A.weight.normal_()
        lora.lora_B.weight.normal_()

    x = torch.randn(4, 8)
    unmerged_out = lora(x)

    lora.merge()
    assert lora.merged is True
    merged_out = lora(x)
    torch.testing.assert_close(merged_out, unmerged_out, atol=1e-6, rtol=1e-5)

    # Second merge call must be idempotent.
    lora.merge()
    torch.testing.assert_close(lora(x), unmerged_out, atol=1e-6, rtol=1e-5)

    lora.unmerge()
    assert lora.merged is False
    torch.testing.assert_close(lora.base_layer.weight, w0, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(lora(x), unmerged_out, atol=1e-6, rtol=1e-5)


def test_inject_lora_and_parameter_counts() -> None:
    torch.manual_seed(3)
    model = nn.ModuleDict(
        {
            "block": _TinyAttentionBlock(d_model=16),
            "head": nn.Linear(16, 5),
        }
    )
    replaced = inject_lora(model, target_modules=["q_proj", "v_proj"], r=4, lora_alpha=8.0)
    assert replaced == ["block.q_proj", "block.v_proj"]

    counts = count_parameters(model)
    # 2 layers * (16*4 + 4*16) = 256 trainable params
    assert counts["trainable_params"] == 256
    assert model["head"].weight.requires_grad is False
    assert model["block"].k_proj.weight.requires_grad is False
    assert model["block"].o_proj.weight.requires_grad is False

    assert merge_all_lora(model) == 2
    assert unmerge_all_lora(model) == 2


def test_lora_validation_errors() -> None:
    base = nn.Linear(4, 4)
    with pytest.raises(ValueError, match="rank"):
        LoRALinear(base, r=0)
    with pytest.raises(ValueError, match="lora_alpha"):
        LoRALinear(base, r=2, lora_alpha=0.0)
    with pytest.raises(ValueError, match="lora_dropout"):
        LoRALinear(base, r=2, lora_dropout=1.0)
    with pytest.raises(TypeError, match="nn.Linear"):
        LoRALinear(nn.ReLU())  # type: ignore[arg-type]


def test_lora_parity_against_peft() -> None:
    """Verify exact forward, gradient, and optimizer-step parity against Hugging Face PEFT."""
    torch.manual_seed(42)
    base_model = _TinyAttentionBlock(d_model=16)
    hand_model = copy.deepcopy(base_model)
    peft_base = copy.deepcopy(base_model)

    r = 4
    lora_alpha = 12
    targets = ["q_proj", "v_proj"]

    inject_lora(hand_model, target_modules=targets, r=r, lora_alpha=lora_alpha, lora_dropout=0.0)
    peft_model = get_peft_model(
        peft_base,
        LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            target_modules=targets,
            bias="none",
        ),
    )

    hand_trainable = sum(p.numel() for p in hand_model.parameters() if p.requires_grad)
    peft_trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    assert hand_trainable == peft_trainable

    # Sync non-zero A and B matrices across both implementations.
    with torch.no_grad():
        for name in targets:
            hand_layer: LoRALinear = getattr(hand_model, name)
            peft_layer = getattr(peft_model.base_model.model, name)
            hand_layer.lora_A.weight.normal_(mean=0.0, std=0.25)
            hand_layer.lora_B.weight.normal_(mean=0.0, std=0.25)
            peft_layer.lora_A["default"].weight.copy_(hand_layer.lora_A.weight)
            peft_layer.lora_B["default"].weight.copy_(hand_layer.lora_B.weight)

    x_hand = torch.randn(4, 6, 16, requires_grad=True)
    x_peft = x_hand.detach().clone().requires_grad_(True)

    y_hand = hand_model(x_hand)
    y_peft = peft_model(x_peft)
    torch.testing.assert_close(y_hand, y_peft, atol=1e-6, rtol=1e-5)

    (y_hand.pow(2).mean()).backward()
    (y_peft.pow(2).mean()).backward()

    assert x_hand.grad is not None and x_peft.grad is not None
    torch.testing.assert_close(x_hand.grad, x_peft.grad, atol=1e-5, rtol=1e-4)

    for name in targets:
        hand_layer = getattr(hand_model, name)
        peft_layer = getattr(peft_model.base_model.model, name)
        assert hand_layer.base_layer.weight.grad is None
        assert peft_layer.base_layer.weight.grad is None
        assert hand_layer.lora_A.weight.grad is not None
        assert hand_layer.lora_B.weight.grad is not None
        torch.testing.assert_close(
            hand_layer.lora_A.weight.grad,
            peft_layer.lora_A["default"].weight.grad,
            atol=1e-5,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            hand_layer.lora_B.weight.grad,
            peft_layer.lora_B["default"].weight.grad,
            atol=1e-5,
            rtol=1e-4,
        )

    opt_hand = torch.optim.AdamW([p for p in hand_model.parameters() if p.requires_grad], lr=1e-2)
    opt_peft = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=1e-2)
    opt_hand.step()
    opt_peft.step()

    x_next = torch.randn(2, 6, 16)
    torch.testing.assert_close(hand_model(x_next), peft_model(x_next), atol=1e-6, rtol=1e-5)
