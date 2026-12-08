"""Phase 4 results table aggregator (R9) and error analysis sampler (R8)."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lora_ft.eval.metrics import parse_prediction_json


def _fmt_pct(metric: dict[str, Any] | None) -> str:
    if not metric or "mean" not in metric:
        return "-"
    mean = float(metric["mean"]) * 100.0
    std = float(metric.get("std", 0.0)) * 100.0
    return f"{mean:.2f}±{std:.2f}%"


def _fmt_num(metric: dict[str, Any] | None, decimals: int = 1) -> str:
    if not metric or "mean" not in metric:
        return "-"
    return f"{float(metric['mean']):.{decimals}f}"


def collect_saved_runs(runs_dir: Path | str) -> list[dict[str, Any]]:
    """Collect all saved ``test_summary.json`` records under ``runs_dir`` (Requirement R9)."""
    root = Path(runs_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("test_summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        timing = data.get("timing_gpu") or data.get("timing_cpu") or {}
        hw = "GPU" if "timing_gpu" in data else "CPU"
        test_full = data.get("test_full", {})
        test_unseen = data.get("test_dedup_unseen", {})
        rows.append(
            {
                "run_path": str(path.relative_to(root)),
                "method": data.get("method", "?"),
                "model_id": data.get("model_id", data.get("method", "?")),
                "locale": data.get("locale", "?"),
                "train_locales": data.get("train_locales", [data.get("locale", "?")]),
                "train_split": data.get("train_split", "train"),
                "n_test": data.get("n_test", 0),
                "hardware": hw,
                "exact_match": test_full.get("exact_match"),
                "dedup_unseen_em": test_unseen.get("exact_match"),
                "intent_accuracy": test_full.get("intent_accuracy"),
                "slot_micro_f1": test_full.get("slot_micro_f1"),
                "json_validity_rate": test_full.get("json_validity_rate"),
                "ms_per_1k": timing.get("ms_per_1k_examples"),
                "peak_vram_gib": timing.get("peak_vram_allocated_gib"),
            }
        )
    return rows


def render_results_markdown(rows: Sequence[dict[str, Any]]) -> str:
    """Render saved experiment results as a Markdown comparison table."""
    lines = [
        "# Saved Results Summary (Generated from Run Files)",
        "",
        "| Run Path | Method | Locale | EM (Full) | EM (Unseen) | Intent Acc | Slot F1 "
        "| JSON Valid | Latency ms/1k (HW) | Peak VRAM (GiB) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lat = f"{_fmt_num(r['ms_per_1k'], 1)} ({r['hardware']})"
        vram = _fmt_num(r["peak_vram_gib"], 2) if r["hardware"] == "GPU" else "CPU"
        lines.append(
            f"| `{r['run_path']}` | `{r['method']}` | `{r['locale']}` | "
            f"{_fmt_pct(r['exact_match'])} | {_fmt_pct(r['dedup_unseen_em'])} | "
            f"{_fmt_pct(r['intent_accuracy'])} | {_fmt_pct(r['slot_micro_f1'])} | "
            f"{_fmt_pct(r['json_validity_rate'])} | {lat} | {vram} |"
        )
    lines.append("")
    return "\n".join(lines)


def _is_prediction_error(row: dict[str, Any]) -> tuple[bool, str]:
    gold = row["gold"]
    gold_intent = str(gold["intent"]).strip()
    gold_slots = Counter((str(s).strip(), str(v).strip()) for s, v in gold["slots"])

    if "pred" in row and isinstance(row["pred"], dict):
        pred_obj = row["pred"]
        pred_intent = str(pred_obj.get("intent", "")).strip()
        raw_slots = pred_obj.get("slots", [])
        pred_slots = Counter((str(s).strip(), str(v).strip()) for s, v in raw_slots)
        if pred_intent != gold_intent and pred_slots != gold_slots:
            return True, "both_intent_and_slots"
        if pred_intent != gold_intent:
            return True, "intent_only"
        if pred_slots != gold_slots:
            return True, "slots_only"
        return False, "correct"

    pred_line = str(row.get("pred_line", row.get("raw_gen", "")))
    parsed = parse_prediction_json(pred_line, strip_fences=True)
    if not parsed.valid_json:
        return True, f"invalid_json:{parsed.error}"
    pred_slots = Counter(parsed.slots)
    if parsed.intent != gold_intent and pred_slots != gold_slots:
        return True, "both_intent_and_slots"
    if parsed.intent != gold_intent:
        return True, "intent_only"
    if pred_slots != gold_slots:
        return True, "slots_only"
    return False, "correct"


def export_error_analysis_sample(
    preds_jsonl: Path | str,
    out_jsonl: Path | str,
    *,
    n_errors: int = 60,
    seed: int = 42,
) -> int:
    """Export a deterministic sample of test errors for hand-categorisation (Requirement R8)."""
    src = Path(preds_jsonl)
    errors: list[dict[str, Any]] = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            is_err, coarse_type = _is_prediction_error(row)
            if is_err:
                errors.append(
                    {
                        **row,
                        "coarse_error_type": coarse_type,
                        "error_category": "",
                        "notes": "",
                    }
                )

    rng = random.Random(seed)
    indices = list(range(len(errors)))
    rng.shuffle(indices)
    chosen = [errors[i] for i in sorted(indices[:n_errors])]

    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in chosen:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(chosen)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Phase 4 Markdown/JSON table from saved runs and R8 error samples."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-md", type=Path, default=Path("runs/results_table.md"))
    parser.add_argument("--out-json", type=Path, default=Path("runs/results_table.json"))
    parser.add_argument("--error-preds", type=Path, default=None)
    parser.add_argument("--error-out", type=Path, default=None)
    parser.add_argument("--n-errors", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rows = collect_saved_runs(args.runs_dir)
    md = render_results_markdown(rows)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    args.out_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(md)

    if args.error_preds is not None and args.error_out is not None:
        count = export_error_analysis_sample(
            args.error_preds,
            args.error_out,
            n_errors=args.n_errors,
            seed=args.seed,
        )
        print(f"Exported {count} error samples to {args.error_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
