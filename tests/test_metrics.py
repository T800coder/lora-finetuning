"""Unit tests for Phase 1 JSON parsing and intent/slot evaluation metrics."""

from __future__ import annotations

import json

import pytest

from lora_ft.eval.metrics import (
    aggregate_seed_metrics,
    parse_prediction_json,
    score_predictions,
)


def test_parse_prediction_json_strict_and_fenced() -> None:
    ok = parse_prediction_json('{"intent": "alarm_set", "slots": [["time", "9 am"]]}')
    assert ok.valid_json is True
    assert ok.intent == "alarm_set"
    assert ok.slots == (("time", "9 am"),)

    bad = parse_prediction_json("not json")
    assert bad.valid_json is False

    bad_slots = parse_prediction_json('{"intent": "alarm_set", "slots": {"time": "9 am"}}')
    assert bad_slots.valid_json is False
    assert bad_slots.error == "slots_must_be_list"

    fenced = '```json\n{"intent": "general_greet", "slots": []}\n```'
    assert parse_prediction_json(fenced, strip_fences=False).valid_json is False
    assert parse_prediction_json(fenced, strip_fences=True).valid_json is True


def test_score_predictions_multiset_duplicates_and_dedup_unseen() -> None:
    golds = [
        {
            "intent": "transport_ticket",
            "slots": [["place_name", "मुंबई"], ["place_name", "दिल्ली"]],
            "in_train_exact": False,
        },
        {
            "intent": "general_greet",
            "slots": [],
            "in_train_exact": True,
        },
        {
            "intent": "alarm_set",
            "slots": [["time", "7 am"]],
            "in_train_exact": False,
        },
    ]
    preds = [
        # Reordered duplicate slots: multiset EM=1, strict ordered EM=0
        json.dumps(
            {
                "intent": "transport_ticket",
                "slots": [["place_name", "दिल्ली"], ["place_name", "मुंबई"]],
            },
            ensure_ascii=False,
        ),
        json.dumps({"intent": "general_greet", "slots": []}),
        "invalid json output",
    ]
    res = score_predictions(golds, preds)
    assert res["n"] == 3
    assert res["json_validity_rate"] == pytest.approx(2 / 3, abs=1e-5)
    assert res["intent_accuracy"] == pytest.approx(2 / 3, abs=1e-5)
    assert res["exact_match"] == pytest.approx(2 / 3, abs=1e-5)
    assert res["strict_ordered_exact_match"] == pytest.approx(1 / 3, abs=1e-5)
    # 2 out of 3 gold slots recovered, 2 predicted -> P=1.0, R=2/3, F1=0.8
    assert res["slot_precision"] == pytest.approx(1.0, abs=1e-5)
    assert res["slot_recall"] == pytest.approx(2 / 3, abs=1e-5)
    assert res["slot_micro_f1"] == pytest.approx(0.8, abs=1e-5)

    unseen = res["dedup_unseen"]
    assert unseen["n"] == 2
    assert unseen["exact_match"] == pytest.approx(0.5, abs=1e-5)


def test_aggregate_seed_metrics_computes_mean_and_std() -> None:
    agg = aggregate_seed_metrics([{"exact_match": 0.4}, {"exact_match": 0.6}])
    assert agg["exact_match"]["mean"] == pytest.approx(0.5, abs=1e-6)
    assert agg["exact_match"]["std"] == pytest.approx(0.141421, abs=1e-5)
    assert agg["exact_match"]["n"] == 2.0
