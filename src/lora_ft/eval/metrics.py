"""Evaluation metrics for JSON intent classification and slot extraction."""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL)


@dataclass(frozen=True)
class ParsedPrediction:
    """Structured result of parsing a predicted JSON output string."""

    valid_json: bool
    intent: str | None
    slots: tuple[tuple[str, str], ...]
    error: str | None = None


def parse_prediction_json(raw_text: str, *, strip_fences: bool = False) -> ParsedPrediction:
    """Parse ``{"intent": "...", "slots": [["type", "value"], ...]}`` strictly."""
    text = raw_text.strip()
    if strip_fences:
        match = _FENCE_RE.match(text)
        if match:
            text = match.group(1).strip()

    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return ParsedPrediction(
            valid_json=False,
            intent=None,
            slots=(),
            error=f"json_decode_error: {exc.msg}",
        )

    if not isinstance(obj, dict):
        return ParsedPrediction(
            valid_json=False,
            intent=None,
            slots=(),
            error=f"expected_object_got_{type(obj).__name__}",
        )

    intent = obj.get("intent")
    if not isinstance(intent, str) or not intent.strip():
        return ParsedPrediction(
            valid_json=False,
            intent=None,
            slots=(),
            error="invalid_or_missing_intent",
        )

    raw_slots = obj.get("slots")
    if not isinstance(raw_slots, list):
        return ParsedPrediction(
            valid_json=False,
            intent=None,
            slots=(),
            error="slots_must_be_list",
        )

    parsed_slots: list[tuple[str, str]] = []
    for item in raw_slots:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
        ):
            return ParsedPrediction(
                valid_json=False,
                intent=None,
                slots=(),
                error="each_slot_must_be_string_pair",
            )
        parsed_slots.append((item[0].strip(), item[1].strip()))

    return ParsedPrediction(
        valid_json=True,
        intent=intent.strip(),
        slots=tuple(parsed_slots),
        error=None,
    )


def _score_slice(
    golds: Sequence[Mapping[str, Any]],
    parsed_preds: Sequence[ParsedPrediction],
) -> dict[str, Any]:
    n = len(golds)
    if n == 0:
        return {
            "n": 0,
            "json_validity_rate": 0.0,
            "intent_accuracy": 0.0,
            "slot_precision": 0.0,
            "slot_recall": 0.0,
            "slot_micro_f1": 0.0,
            "exact_match": 0.0,
            "strict_ordered_exact_match": 0.0,
        }

    valid_count = 0
    intent_correct = 0
    exact_match_count = 0
    strict_exact_count = 0
    tp = 0
    total_pred_slots = 0
    total_gold_slots = 0

    for gold, pred in zip(golds, parsed_preds, strict=True):
        gold_intent = str(gold["intent"]).strip()
        gold_slots = tuple((str(s).strip(), str(v).strip()) for s, v in gold["slots"])
        gold_counter = Counter(gold_slots)
        total_gold_slots += len(gold_slots)

        if not pred.valid_json:
            continue
        valid_count += 1

        pred_counter = Counter(pred.slots)
        total_pred_slots += len(pred.slots)
        tp += sum((pred_counter & gold_counter).values())

        intent_ok = pred.intent == gold_intent
        if intent_ok:
            intent_correct += 1
            if pred_counter == gold_counter:
                exact_match_count += 1
            if pred.slots == gold_slots:
                strict_exact_count += 1

    if total_pred_slots == 0 and total_gold_slots == 0:
        precision = 1.0
        recall = 1.0
        f1 = 1.0
    else:
        precision = tp / total_pred_slots if total_pred_slots > 0 else 0.0
        recall = tp / total_gold_slots if total_gold_slots > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "n": n,
        "json_validity_rate": round(valid_count / n, 6),
        "intent_accuracy": round(intent_correct / n, 6),
        "slot_precision": round(precision, 6),
        "slot_recall": round(recall, 6),
        "slot_micro_f1": round(f1, 6),
        "exact_match": round(exact_match_count / n, 6),
        "strict_ordered_exact_match": round(strict_exact_count / n, 6),
    }


def score_predictions(
    golds: Sequence[Mapping[str, Any]],
    raw_preds: Sequence[str],
    *,
    strip_fences: bool = False,
) -> dict[str, Any]:
    """Score raw JSON predictions against gold MASSIVE records (full + dedup unseen)."""
    if len(golds) != len(raw_preds):
        raise ValueError(
            f"Length mismatch: {len(golds)} gold examples vs {len(raw_preds)} predictions"
        )

    parsed = [parse_prediction_json(raw, strip_fences=strip_fences) for raw in raw_preds]
    full_scores = _score_slice(golds, parsed)

    unseen_pairs = [
        (g, p)
        for g, p in zip(golds, parsed, strict=True)
        if not bool(g.get("in_train_exact", False))
    ]
    unseen_golds = [g for g, _ in unseen_pairs]
    unseen_preds = [p for _, p in unseen_pairs]
    full_scores["dedup_unseen"] = _score_slice(unseen_golds, unseen_preds)
    return full_scores


def aggregate_seed_metrics(
    seed_metrics: Sequence[Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Aggregate per-seed scalar metrics into mean, sample std, min, max, and count (R4)."""
    if not seed_metrics:
        return {}
    keys = [
        k
        for k, v in seed_metrics[0].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = [float(m[key]) for m in seed_metrics]
        n = len(vals)
        mean_val = statistics.fmean(vals)
        std_val = statistics.stdev(vals) if n >= 2 else 0.0
        summary[key] = {
            "mean": round(mean_val, 6),
            "std": round(std_val, 6),
            "min": round(min(vals), 6),
            "max": round(max(vals), 6),
            "n": float(n),
        }
    return summary
