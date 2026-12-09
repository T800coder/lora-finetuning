"""Unit tests for Decision A5 fresh-set evaluation and summary reporting."""

from __future__ import annotations

import json
from pathlib import Path

from lora_ft.data.splits import write_jsonl
from lora_ft.eval.fresh_eval import eval_classical_fresh, render_fresh_summary


def test_eval_classical_fresh_and_render_summary(tmp_path: Path) -> None:
    splits_dir = tmp_path / "processed"
    hi_dir = splits_dir / "hi-IN"

    train_rows = [
        {
            "id": "1",
            "locale": "hi-IN",
            "partition": "train",
            "scenario": "alarm",
            "intent": "alarm_set",
            "utt": "सुबह सात बजे का अलार्म लगा दो",
            "slots": [["time", "सुबह सात बजे"]],
        },
        {
            "id": "2",
            "locale": "hi-IN",
            "partition": "train",
            "scenario": "alarm",
            "intent": "alarm_set",
            "utt": "आठ बजे का अलार्म लगाओ",
            "slots": [["time", "आठ बजे"]],
        },
        {
            "id": "3",
            "locale": "hi-IN",
            "partition": "train",
            "scenario": "weather",
            "intent": "weather_query",
            "utt": "दिल्ली में मौसम कैसा है",
            "slots": [["place_name", "दिल्ली"]],
        },
        {
            "id": "4",
            "locale": "hi-IN",
            "partition": "train",
            "scenario": "weather",
            "intent": "weather_query",
            "utt": "लखनऊ में आज बारिश होगी क्या",
            "slots": [["place_name", "लखनऊ"], ["date", "आज"]],
        },
    ]
    fresh_rows = [
        {
            "id": "fresh_001",
            "locale": "hi-IN",
            "partition": "fresh_test",
            "scenario": "alarm",
            "intent": "alarm_set",
            "utt": "छह बजे का अलार्म लगा दो",
            "slots": [["time", "छह बजे"]],
        },
        {
            "id": "fresh_002",
            "locale": "hi-IN",
            "partition": "fresh_test",
            "scenario": "weather",
            "intent": "weather_query",
            "utt": "मुंबई में मौसम कैसा है",
            "slots": [["place_name", "मुंबई"]],
        },
    ]

    write_jsonl(hi_dir / "train.jsonl", train_rows)
    write_jsonl(hi_dir / "dev.jsonl", train_rows[:2])
    fresh_jsonl = tmp_path / "hi_IN_fresh.jsonl"
    write_jsonl(fresh_jsonl, fresh_rows)

    out_dir = tmp_path / "fresh_eval"
    summary = eval_classical_fresh(
        splits_dir=splits_dir,
        fresh_jsonl=fresh_jsonl,
        out_dir=out_dir,
        seeds=(42, 43),
    )
    assert summary["n_fresh"] == 2
    assert (out_dir / "classical_summary.json").exists()
    assert (out_dir / "classical_predictions_seed42.jsonl").exists()
    assert (out_dir / "classical_manifest.json").exists()

    md_path, json_path = render_fresh_summary(out_dir)
    assert md_path.exists()
    assert json_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "`classical_tfidf_sgd`" in md_text
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed) == 1
