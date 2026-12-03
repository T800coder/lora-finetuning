"""Unit tests for Phase 0 fertility and smoke-batch utilities."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lora_ft.data.massive import MassiveExample
from lora_ft.phase0.probe import (
    _align_parallel_examples,
    _build_smoke_batch,
    _render_markdown_summary,
    compute_tokenizer_fertility,
    run_phase0_probe,
)


class _DummyWordTokenizer:
    """Deterministic whitespace+character tokenizer for offline unit testing."""

    pad_token_id = 0
    eos_token_id = 2
    pad_token = "<pad>"
    eos_token = "</s>"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        # Split on whitespace; split non-ASCII words into 2 tokens to simulate higher fertility
        tokens: list[int] = [1] if add_special_tokens else []
        for word in text.split():
            if all(ord(ch) < 128 for ch in word):
                tokens.append(10 + (len(word) % 50))
            else:
                tokens.extend([60 + (len(word) % 30), 61 + (len(word) % 30)])
        return tokens


def _make_example(eid: str, locale: str, utt: str, partition: str = "dev") -> MassiveExample:
    return MassiveExample(
        id=eid,
        locale=locale,
        partition=partition,
        scenario="alarm",
        intent="alarm_set",
        utt=utt,
        annot_utt=utt,
        slots=(),
        reconstructed_utt=utt,
    )


def test_compute_tokenizer_fertility_parallel() -> None:
    hi = [_make_example("1", "hi-IN", "सुबह अलार्म"), _make_example("2", "hi-IN", "नमस्ते")]
    en = [_make_example("1", "en-US", "morning alarm"), _make_example("2", "en-US", "hello")]
    paired = _align_parallel_examples(hi, en, partition="dev")
    assert len(paired) == 2

    tok = _DummyWordTokenizer()
    fert = compute_tokenizer_fertility(tok, paired)
    assert fert["hi-IN"]["total_utt_tokens"] == 6
    assert fert["en-US"]["total_utt_tokens"] == 3
    assert fert["hi_to_en_utt_token_ratio"] == 2.0


def test_build_smoke_batch_masks_prompt_and_padding() -> None:
    tok = _DummyWordTokenizer()
    examples = [
        _make_example("1", "hi-IN", "अलार्म लगाओ", partition="train"),
        _make_example("2", "hi-IN", "सुबह सात बजे मुझे जगा देना", partition="train"),
    ]
    batch = _build_smoke_batch(tok, examples, batch_size=2, max_length=128)
    assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
    assert batch["input_ids"].shape[0] == 2
    assert batch["labels"].shape == batch["input_ids"].shape
    # Prompt prefix is masked with -100 while target tokens are supervised
    assert (batch["labels"][0] == -100).any().item()
    assert (batch["labels"][0] != -100).any().item()
    # Padding positions must have attention_mask==0 and label==-100
    pad_positions = batch["attention_mask"] == 0
    assert (batch["labels"][pad_positions] == -100).all().item()


def test_render_markdown_summary_formats_table() -> None:
    md = _render_markdown_summary(
        {
            "data_hash": "abc123",
            "num_paired_dev_examples": 2033,
            "slot_format": "pairs",
            "cuda_available": False,
            "models": [
                {
                    "model_id": "Qwen/Qwen3-1.7B-Base",
                    "status": "tokenizer_only",
                    "fertility": {
                        "hi-IN": {"tokens_per_utt_mean": 12.5},
                        "en-US": {"tokens_per_utt_mean": 7.5},
                        "hi_to_en_utt_token_ratio": 1.6667,
                    },
                }
            ],
        }
    )
    assert "Qwen/Qwen3-1.7B-Base" in md
    assert "1.6667" in md


def test_run_phase0_probe_require_cuda_fails_without_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is required"):
        run_phase0_probe(data_dir=tmp_path, out_dir=tmp_path / "out", require_cuda=True)
