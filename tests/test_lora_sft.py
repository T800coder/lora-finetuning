"""Unit tests for Phase 3 LoRA SFT dataset masking and training loop."""

from __future__ import annotations

from pathlib import Path

import pytest
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

import lora_ft.training.lora_sft as sft_mod
from lora_ft.data.splits import write_jsonl
from lora_ft.training.lora_sft import SFTDataset, collate_sft_batch, run_lora_sft


class _DummySFTTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    pad_token = "<pad>"
    eos_token = "</s>"
    padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [1] if add_special_tokens else []
        for ch in text:
            ids.append(4 + (ord(ch) % 50))
        return ids

    def __call__(
        self,
        texts,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = False,
    ):
        import torch

        rows = [self.encode(t, add_special_tokens=True) for t in texts]
        max_len = max(len(r) for r in rows)
        if self.padding_side == "left":
            padded = [[0] * (max_len - len(r)) + r for r in rows]
            masks = [[0] * (max_len - len(r)) + [1] * len(r) for r in rows]
        else:
            padded = [r + [0] * (max_len - len(r)) for r in rows]
            masks = [[1] * len(r) + [0] * (max_len - len(r)) for r in rows]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def batch_decode(self, sequences, skip_special_tokens: bool = True) -> list[str]:
        return ['{"intent": "alarm_set", "slots": []}' for _ in range(len(sequences))]

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]


def test_sft_dataset_masks_prompt_and_padding() -> None:
    tok = _DummySFTTokenizer()
    rows = [
        {"locale": "hi-IN", "utt": "अलार्म", "target_json": '{"intent":"alarm_set","slots":[]}'},
        {"locale": "en-US", "utt": "hi", "target_json": '{"intent":"general_greet","slots":[]}'},
    ]
    ds = SFTDataset(rows, tok, max_length=256)
    batch = collate_sft_batch([ds[0], ds[1]], pad_token_id=0)

    assert batch["input_ids"].shape == batch["labels"].shape
    # Prompt prefix is masked with -100; target JSON + EOS is supervised
    assert (batch["labels"][0] == -100).any().item()
    assert (batch["labels"][0] != -100).any().item()
    pad_mask = batch["attention_mask"] == 0
    assert (batch["labels"][pad_mask] == -100).all().item()


def test_run_lora_sft_tiny_llama_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        {
            "id": "1",
            "locale": "hi-IN",
            "intent": "alarm_set",
            "utt": "अलार्म",
            "slots": [],
            "target_json": '{"intent": "alarm_set", "slots": []}',
            "in_train_exact": False,
        },
        {
            "id": "2",
            "locale": "hi-IN",
            "intent": "general_greet",
            "utt": "नमस्ते",
            "slots": [],
            "target_json": '{"intent": "general_greet", "slots": []}',
            "in_train_exact": True,
        },
    ]
    splits_dir = tmp_path / "splits"
    write_jsonl(splits_dir / "hi-IN" / "train.jsonl", rows)
    write_jsonl(splits_dir / "hi-IN" / "dev.jsonl", rows)
    write_jsonl(splits_dir / "hi-IN" / "test.jsonl", rows)

    def _fake_load(*args, **kwargs):
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        return LlamaForCausalLM(cfg), _DummySFTTokenizer(), "tiny-llama"

    monkeypatch.setattr(sft_mod, "_load_base_for_sft", _fake_load)
    # Keep generate_batched fast without HF stop_strings needing a real PreTrainedTokenizerBase
    assert AutoTokenizer is not None
    monkeypatch.setattr(
        sft_mod,
        "generate_batched",
        lambda model, tok, prompts, **kw: (
            ['{"intent": "alarm_set", "slots": []}' for _ in prompts],
            {
                "inference_sec": 0.05,
                "ms_per_1k_examples": 25.0,
                "examples_per_sec": 40.0,
                "peak_vram_allocated_gib": 0.1,
            },
        ),
    )

    out_dir = tmp_path / "out"
    dev_summary = run_lora_sft(
        model_id="meta-llama/Llama-3.2-3B",
        splits_dir=splits_dir,
        out_dir=out_dir,
        train_locales=("hi-IN",),
        eval_locales=("hi-IN",),
        lora_r=4,
        epochs=1,
        batch_size=2,
        grad_accum=1,
        max_length=128,
        seeds=(42, 43),
        eval_test=True,
        local_models_dir=None,
    )
    assert dev_summary["trainable_params"] > 0
    assert (out_dir / "dev_summary.json").exists()
    assert (out_dir / "hi-IN" / "test_summary.json").exists()
    assert (out_dir / "hi-IN" / "manifest.json").exists()
    assert (out_dir / "adapter_seed42" / "adapter_config.json").exists()
