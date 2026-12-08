"""Unit tests for Phase 4 saved-run results aggregator and R8 error sampler."""

from __future__ import annotations

import json
from pathlib import Path

from lora_ft.eval.report import (
    collect_saved_runs,
    export_error_analysis_sample,
    render_results_markdown,
)


def test_collect_saved_runs_and_render_markdown(tmp_path: Path) -> None:
    summary_path = tmp_path / "phase2" / "classical" / "hi-IN" / "test_summary.json"
    summary_path.parent.mkdir(parents=True)
    summary_path.write_text(
        json.dumps(
            {
                "method": "classical_tfidf_sgd",
                "locale": "hi-IN",
                "n_test": 2974,
                "test_full": {
                    "exact_match": {"mean": 0.5, "std": 0.01},
                    "intent_accuracy": {"mean": 0.8, "std": 0.005},
                    "slot_micro_f1": {"mean": 0.6, "std": 0.02},
                    "json_validity_rate": {"mean": 1.0, "std": 0.0},
                },
                "test_dedup_unseen": {"exact_match": {"mean": 0.48, "std": 0.01}},
                "timing_cpu": {"ms_per_1k_examples": {"mean": 62.5, "std": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    rows = collect_saved_runs(tmp_path)
    assert len(rows) == 1
    md = render_results_markdown(rows)
    assert "classical_tfidf_sgd" in md
    assert "50.00±1.00%" in md


def test_export_error_analysis_sample_filters_and_tags_errors(tmp_path: Path) -> None:
    preds_path = tmp_path / "preds.jsonl"
    rows = [
        {
            "id": "1",
            "utt": "ok",
            "gold": {"intent": "alarm_set", "slots": []},
            "pred_line": '{"intent": "alarm_set", "slots": []}',
        },
        {
            "id": "2",
            "utt": "bad json",
            "gold": {"intent": "alarm_set", "slots": []},
            "pred_line": "not json",
        },
        {
            "id": "3",
            "utt": "wrong slot",
            "gold": {"intent": "alarm_set", "slots": [["time", "7 am"]]},
            "pred_line": '{"intent": "alarm_set", "slots": []}',
        },
    ]
    preds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_path = tmp_path / "errors.jsonl"
    n_exported = export_error_analysis_sample(preds_path, out_path, n_errors=5, seed=42)
    assert n_exported == 2
    exported = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert [e["id"] for e in exported] == ["2", "3"]
    assert exported[0]["coarse_error_type"].startswith("invalid_json:")
    assert exported[1]["coarse_error_type"] == "slots_only"
    assert exported[0]["error_category"] == ""
