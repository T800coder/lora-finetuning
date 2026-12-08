"""Unit tests for Phase 2C joint intent + BIO slot encoder baseline."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertModel

import lora_ft.baselines.encoder as enc_mod
from lora_ft.baselines.encoder import (
    JointIntentSlotEncoder,
    WordBIODataset,
    build_label_maps,
    encode_word_bio_batch,
    run_encoder_experiment,
)
from lora_ft.data.splits import write_jsonl


class _DummyEncoding(dict):
    def __init__(self, input_ids, attention_mask, word_id_rows):
        super().__init__(input_ids=input_ids, attention_mask=attention_mask)
        self._word_id_rows = word_id_rows

    def word_ids(self, batch_index: int = 0):
        return self._word_id_rows[batch_index]


class _DummySplitTokenizer:
    """Fast-like word-split tokenizer generating 2 subwords per word for alignment tests."""

    def __call__(
        self,
        words_batch,
        *,
        is_split_into_words: bool = True,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 64,
        return_tensors: str = "pt",
    ):
        assert is_split_into_words is True
        rows = []
        w_id_rows = []
        for words in words_batch:
            ids = [2]  # [CLS]
            w_ids: list[int | None] = [None]
            for w_idx, word in enumerate(words):
                tok_base = 10 + (sum(ord(c) for c in word) % 40)
                ids.extend([tok_base, tok_base + 1])
                w_ids.extend([w_idx, w_idx])
            ids.append(3)  # [SEP]
            w_ids.append(None)
            rows.append(ids[:max_length])
            w_id_rows.append(w_ids[:max_length])

        max_len = max(len(r) for r in rows)
        padded = [r + [0] * (max_len - len(r)) for r in rows]
        masks = [[1] * len(r) + [0] * (max_len - len(r)) for r in rows]
        padded_w = [w + [None] * (max_len - len(w)) for w in w_id_rows]
        return _DummyEncoding(
            torch.tensor(padded, dtype=torch.long),
            torch.tensor(masks, dtype=torch.long),
            padded_w,
        )


def test_word_bio_subword_alignment_and_joint_loss() -> None:
    records = [
        {
            "id": "1",
            "intent": "alarm_set",
            "utt": "wake at 7 am",
            "slots": [["time", "7 am"]],
            "target_json": '{"intent": "alarm_set", "slots": [["time", "7 am"]]}',
            "in_train_exact": False,
        },
        {
            "id": "2",
            "intent": "general_greet",
            "utt": "hello",
            "slots": [],
            "target_json": '{"intent": "general_greet", "slots": []}',
            "in_train_exact": False,
        },
    ]
    intent2id, id2intent, bio2id, id2bio = build_label_maps(records)
    ds = WordBIODataset(records, intent2id=intent2id, bio2id=bio2id)
    tok = _DummySplitTokenizer()
    batch = encode_word_bio_batch([ds[0], ds[1]], tok, max_length=32)

    # First subword of "7" and "am" hold B-time and I-time; continuation subwords are -100.
    row0_labels = batch["slot_labels"][0].tolist()
    assert row0_labels[0] == -100  # [CLS]
    assert row0_labels[5] == bio2id["B-time"]
    assert row0_labels[6] == -100  # continuation subword of "7"
    assert row0_labels[7] == bio2id["I-time"]

    cfg = BertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
    )
    model = JointIntentSlotEncoder(
        BertModel(cfg), num_intents=len(id2intent), num_bio_tags=len(id2bio)
    )
    out = model(
        batch["input_ids"],
        batch["attention_mask"],
        intent_labels=batch["intent_labels"],
        slot_labels=batch["slot_labels"],
    )
    assert out["loss"] is not None and torch.isfinite(out["loss"]).item()
    out["loss"].backward()


def test_run_encoder_experiment_mocked_tiny_bert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        {
            "id": "1",
            "intent": "alarm_set",
            "utt": "अलार्म सात बजे",
            "slots": [["time", "सात बजे"]],
            "target_json": '{"intent": "alarm_set", "slots": [["time", "सात बजे"]]}',
            "in_train_exact": False,
        },
        {
            "id": "2",
            "intent": "general_greet",
            "utt": "नमस्ते",
            "slots": [],
            "target_json": '{"intent": "general_greet", "slots": []}',
            "in_train_exact": True,
        },
    ]
    loc_dir = tmp_path / "hi-IN"
    out_dir = tmp_path / "out"
    write_jsonl(loc_dir / "train.jsonl", rows)
    write_jsonl(loc_dir / "dev.jsonl", rows)
    write_jsonl(loc_dir / "test.jsonl", rows)

    def _fake_load(*args, **kwargs):
        cfg = BertConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        return BertModel(cfg), _DummySplitTokenizer(), "tiny-bert"

    monkeypatch.setattr(enc_mod, "_load_encoder_backbone_and_tokenizer", _fake_load)

    summary = run_encoder_experiment(
        model_id="FacebookAI/xlm-roberta-base",
        locale_dir=loc_dir,
        out_dir=out_dir,
        locale="hi-IN",
        lrs=(1e-3,),
        epochs=1,
        batch_size=2,
        sweep_seeds=(42,),
        final_seeds=(42, 43),
        eval_test=True,
        local_models_dir=None,
    )
    assert summary["test_full"]["json_validity_rate"]["mean"] == 1.0
    assert (out_dir / "dev_sweep.json").exists()
    assert (out_dir / "test_summary.json").exists()
    assert (out_dir / "manifest.json").exists()
