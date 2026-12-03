"""Unit tests for Phase 2A classical TF-IDF + linear intent/slot baseline."""

from __future__ import annotations

import json
from pathlib import Path

from lora_ft.baselines.classical import (
    ClassicalIntentSlotModel,
    align_slots_to_bio,
    decode_bio_to_slots,
    run_classical_locale,
)
from lora_ft.data.splits import write_jsonl


def test_align_and_decode_bio_preserves_duplicate_slots() -> None:
    utt = "मुंबई से दिल्ली की ट्रेन बुक करो"
    slots = [["place_name", "मुंबई"], ["place_name", "दिल्ली"]]
    tokens, tags = align_slots_to_bio(utt, slots)
    assert tokens == ["मुंबई", "से", "दिल्ली", "की", "ट्रेन", "बुक", "करो"]
    assert tags == ["B-place_name", "O", "B-place_name", "O", "O", "O", "O"]
    assert decode_bio_to_slots(tokens, tags) == slots

    multi_tok_utt = "wake up at nine thirty am tomorrow"
    mt_tokens, mt_tags = align_slots_to_bio(
        multi_tok_utt, [["time", "nine thirty am"], ["date", "tomorrow"]]
    )
    assert mt_tags == ["O", "O", "O", "B-time", "I-time", "I-time", "B-date"]
    assert decode_bio_to_slots(mt_tokens, mt_tags) == [
        ["time", "nine thirty am"],
        ["date", "tomorrow"],
    ]


def test_classical_fit_predict_and_end_to_end_runner(tmp_path: Path) -> None:
    train_rows = [
        {
            "id": "1",
            "intent": "alarm_set",
            "utt": "wake me at 7 am",
            "slots": [["time", "7 am"]],
            "target_json": '{"intent": "alarm_set", "slots": [["time", "7 am"]]}',
            "in_train_exact": False,
        },
        {
            "id": "2",
            "intent": "alarm_set",
            "utt": "set alarm for 8 am",
            "slots": [["time", "8 am"]],
            "target_json": '{"intent": "alarm_set", "slots": [["time", "8 am"]]}',
            "in_train_exact": False,
        },
        {
            "id": "3",
            "intent": "general_greet",
            "utt": "hello there",
            "slots": [],
            "target_json": '{"intent": "general_greet", "slots": []}',
            "in_train_exact": False,
        },
        {
            "id": "4",
            "intent": "general_greet",
            "utt": "hi friend",
            "slots": [],
            "target_json": '{"intent": "general_greet", "slots": []}',
            "in_train_exact": False,
        },
    ]
    locale_dir = tmp_path / "en-US"
    out_dir = tmp_path / "out" / "en-US"
    write_jsonl(locale_dir / "train.jsonl", train_rows)
    write_jsonl(locale_dir / "dev.jsonl", train_rows[:2])
    write_jsonl(locale_dir / "test.jsonl", train_rows[1:3])

    model = ClassicalIntentSlotModel(alpha=1e-4, seed=42).fit(train_rows)
    preds = model.predict_json(train_rows)
    assert len(preds) == 4
    assert all("intent" in json.loads(p) for p in preds)

    summary = run_classical_locale(
        locale_dir=locale_dir,
        out_dir=out_dir,
        locale="en-US",
        alphas=(1e-4, 1e-3),
        sweep_seeds=(42, 43),
        final_seeds=(42, 43, 44),
    )
    assert summary["test_full"]["json_validity_rate"]["mean"] == 1.0
    assert (out_dir / "test_summary.json").exists()
    assert (out_dir / "dev_sweep.json").exists()
    assert (out_dir / "manifest.json").exists()
