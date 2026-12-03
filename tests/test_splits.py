"""Unit tests for Phase 1 frozen splits and stratified D4 subsets."""

from __future__ import annotations

import json
from pathlib import Path

from lora_ft.data.splits import build_frozen_splits, load_split_jsonl, stratified_subset


def _write_raw_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_stratified_subset_covers_all_intents_and_is_deterministic() -> None:
    records = [
        {"id": str(i), "intent": f"intent_{i % 6}", "utt": f"utt {i}", "slots": []}
        for i in range(60)
    ]
    sub_a = stratified_subset(records, 0.2, seed=42)
    sub_b = stratified_subset(records, 0.2, seed=42)
    assert len(sub_a) == 12
    assert sub_a == sub_b
    assert {r["intent"] for r in sub_a} == {f"intent_{k}" for k in range(6)}


def test_build_frozen_splits_flags_train_overlap_and_hashes(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    hi_rows = [
        {
            "id": "1",
            "locale": "hi-IN",
            "partition": "train",
            "scenario": "alarm",
            "intent": "alarm_set",
            "utt": "सुबह सात बजे अलार्म लगाओ",
            "annot_utt": "[time : सुबह सात बजे] अलार्म लगाओ",
        },
        {
            "id": "2",
            "locale": "hi-IN",
            "partition": "train",
            "scenario": "general",
            "intent": "general_greet",
            "utt": "नमस्ते",
            "annot_utt": "नमस्ते",
        },
        {
            "id": "3",
            "locale": "hi-IN",
            "partition": "dev",
            "scenario": "alarm",
            "intent": "alarm_set",
            "utt": "सुबह आठ बजे अलार्म लगाओ",
            "annot_utt": "[time : सुबह आठ बजे] अलार्म लगाओ",
        },
        {
            "id": "4",
            "locale": "hi-IN",
            "partition": "test",
            "scenario": "general",
            "intent": "general_greet",
            "utt": "नमस्ते",
            "annot_utt": "नमस्ते",
        },
        {
            "id": "5",
            "locale": "hi-IN",
            "partition": "test",
            "scenario": "alarm",
            "intent": "alarm_set",
            "utt": "नौ बजे अलार्म लगाओ",
            "annot_utt": "[time : नौ बजे] अलार्म लगाओ",
        },
    ]
    _write_raw_jsonl(raw_dir / "hi-IN.jsonl", hi_rows)

    manifest = build_frozen_splits(raw_dir=raw_dir, out_dir=out_dir, locales=("hi-IN",))
    assert (out_dir / "splits_manifest.json").exists()
    assert manifest["locales"]["hi-IN"]["splits"]["test"]["in_train_exact_count"] == 1

    test_rows = load_split_jsonl(out_dir / "hi-IN" / "test.jsonl")
    assert test_rows[0]["in_train_exact"] is True
    assert test_rows[1]["in_train_exact"] is False
    assert json.loads(test_rows[1]["target_json"]) == {
        "intent": "alarm_set",
        "slots": [["time", "नौ बजे"]],
    }
