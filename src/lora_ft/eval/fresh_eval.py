"""Decision A5 contamination-guard evaluation on fresh hand-labelled Hindi utterances."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv

from lora_ft.baselines.classical import ClassicalIntentSlotModel
from lora_ft.baselines.encoder import _train_single_encoder_seed, build_label_maps
from lora_ft.baselines.prompting import (
    _load_lm_and_tokenizer,
    extract_first_json_line,
    format_prompt,
    generate_batched,
    sample_few_shot_demos,
)
from lora_ft.data.splits import load_split_jsonl, write_jsonl
from lora_ft.eval.metrics import aggregate_seed_metrics, score_predictions
from lora_ft.manifest import write_manifest
from lora_ft.phase0.probe import format_sft_prompt
from lora_ft.training.lora_sft import _load_base_for_sft

DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)


def _save_prediction_rows(
    out_path: Path,
    eval_rows: Sequence[dict[str, Any]],
    pred_lines: Sequence[str],
    raw_gens: Sequence[str] | None = None,
) -> None:
    records: list[dict[str, Any]] = []
    for idx, (row, pred) in enumerate(zip(eval_rows, pred_lines, strict=True)):
        rec: dict[str, Any] = {
            "id": row["id"],
            "utt": row["utt"],
            "gold": {"intent": row["intent"], "slots": row["slots"]},
            "pred_line": pred,
        }
        if raw_gens is not None:
            rec["raw_gen"] = raw_gens[idx]
        records.append(rec)
    write_jsonl(out_path, records)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def eval_classical_fresh(
    *,
    splits_dir: Path,
    fresh_jsonl: Path,
    out_dir: Path,
    locale: str = "hi-IN",
    alpha: float = 1e-5,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Fit classical TF-IDF + SGD on ``train`` and score on fresh utterances."""
    train_path = splits_dir / locale / "train.jsonl"
    dev_path = splits_dir / locale / "dev.jsonl"
    train_rows = load_split_jsonl(train_path)
    dev_rows = load_split_jsonl(dev_path)
    fresh_rows = load_split_jsonl(fresh_jsonl)

    per_seed: list[dict[str, float]] = []
    seed42_preds: list[str] = []

    for idx, seed in enumerate(seeds):
        model = ClassicalIntentSlotModel(alpha=alpha, seed=seed).fit(train_rows)
        _ = model.predict_json(dev_rows[:64])
        t0 = time.perf_counter()
        preds = model.predict_json(fresh_rows)
        elapsed = time.perf_counter() - t0
        scores = score_predictions(fresh_rows, preds)
        n = max(1, len(fresh_rows))
        per_seed.append(
            {
                "seed": float(seed),
                "exact_match": float(scores["exact_match"]),
                "intent_accuracy": float(scores["intent_accuracy"]),
                "slot_micro_f1": float(scores["slot_micro_f1"]),
                "json_validity_rate": float(scores["json_validity_rate"]),
                "ms_per_1k_examples": round((elapsed / n) * 1000.0 * 1000.0, 3),
            }
        )
        if idx == 0:
            seed42_preds = preds

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_prediction_rows(out_dir / "classical_predictions_seed42.jsonl", fresh_rows, seed42_preds)

    summary = {
        "name": "classical_tfidf_sgd",
        "method": "classical_tfidf_sgd",
        "model_id": "classical_tfidf_sgd",
        "locale": locale,
        "hardware": "CPU",
        "n_fresh": len(fresh_rows),
        "seeds": list(seeds),
        "metrics": aggregate_seed_metrics(per_seed),
        "per_seed": per_seed,
    }
    _write_json(out_dir / "classical_summary.json", summary)
    write_manifest(
        out_dir / "classical_manifest.json",
        run_name="fresh_classical_tfidf_sgd",
        phase="phase4_fresh_eval",
        model_id="classical_tfidf_sgd",
        seed=seeds[0],
        config={"locale": locale, "alpha": alpha, "seeds": list(seeds), "n_fresh": len(fresh_rows)},
        data_files=[train_path, fresh_jsonl],
    )
    return summary


def eval_prompting_fresh(
    *,
    model_id: str,
    run_name: str,
    splits_dir: Path,
    fresh_jsonl: Path,
    out_dir: Path,
    locale: str = "hi-IN",
    k_shot: int = 0,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    batch_size: int = 16,
    max_new_tokens: int = 96,
    load_in_4bit: bool = False,
    local_models_dir: Path | None = Path("models"),
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Score zero-shot or k-shot prompting on fresh utterances."""
    load_dotenv()
    hf_token = os.environ.get("HF_TOKEN") or None
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        local_files_only = True
    if local_files_only:
        os.environ.setdefault("USE_HUB_KERNELS", "0")

    train_path = splits_dir / locale / "train.jsonl"
    dev_path = splits_dir / locale / "dev.jsonl"
    train_rows = load_split_jsonl(train_path)
    dev_rows = load_split_jsonl(dev_path)
    fresh_rows = load_split_jsonl(fresh_jsonl)
    intents = sorted({str(r["intent"]) for r in train_rows})

    effective_seeds = (seeds[0],) if k_shot == 0 else tuple(seeds)
    model, tokenizer, resolved = _load_lm_and_tokenizer(
        model_id,
        local_models_dir=local_models_dir,
        load_in_4bit=load_in_4bit,
        local_files_only=local_files_only,
        hf_token=hf_token,
    )

    per_seed: list[dict[str, float]] = []
    first_preds: list[str] = []
    first_raw: list[str] = []

    try:
        for idx, seed in enumerate(effective_seeds):
            demos = sample_few_shot_demos(train_rows, k=k_shot, seed=seed)
            warmup_prompts = [
                format_prompt(str(r["utt"]), locale=locale, intents=intents, demos=demos)
                for r in dev_rows[: min(batch_size, len(dev_rows))]
            ]
            prompts = [
                format_prompt(str(r["utt"]), locale=locale, intents=intents, demos=demos)
                for r in fresh_rows
            ]
            raw_gens, timing = generate_batched(
                model,
                tokenizer,
                prompts,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                warmup_prompts=warmup_prompts,
            )
            preds = [extract_first_json_line(g) for g in raw_gens]
            scores = score_predictions(fresh_rows, preds, strip_fences=True)
            per_seed.append(
                {
                    "seed": float(seed),
                    "exact_match": float(scores["exact_match"]),
                    "intent_accuracy": float(scores["intent_accuracy"]),
                    "slot_micro_f1": float(scores["slot_micro_f1"]),
                    "json_validity_rate": float(scores["json_validity_rate"]),
                    "ms_per_1k_examples": float(timing["ms_per_1k_examples"]),
                    "peak_vram_allocated_gib": float(timing["peak_vram_allocated_gib"]),
                }
            )
            if idx == 0:
                first_preds = preds
                first_raw = raw_gens
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_prediction_rows(
        out_dir / f"{run_name}_predictions_seed{effective_seeds[0]}.jsonl",
        fresh_rows,
        first_preds,
        first_raw,
    )
    summary = {
        "name": run_name,
        "method": f"{'qlora4bit' if load_in_4bit else 'bf16'}_{k_shot}shot",
        "model_id": model_id,
        "resolved_source": resolved,
        "locale": locale,
        "hardware": "GPU" if torch.cuda.is_available() else "CPU",
        "n_fresh": len(fresh_rows),
        "seeds": list(effective_seeds),
        "metrics": aggregate_seed_metrics(per_seed),
        "per_seed": per_seed,
    }
    _write_json(out_dir / f"{run_name}_summary.json", summary)
    write_manifest(
        out_dir / f"{run_name}_manifest.json",
        run_name=f"fresh_{run_name}",
        phase="phase4_fresh_eval",
        model_id=model_id,
        seed=effective_seeds[0],
        config={"run_name": run_name, "k_shot": k_shot, "load_in_4bit": load_in_4bit},
        data_files=[train_path, fresh_jsonl],
    )
    return summary


def eval_adapter_fresh(
    *,
    model_id: str,
    adapter_dir: Path,
    run_name: str,
    splits_dir: Path,
    fresh_jsonl: Path,
    out_dir: Path,
    locale: str = "hi-IN",
    load_in_4bit: bool = False,
    batch_size: int = 32,
    max_new_tokens: int = 96,
    local_models_dir: Path | None = Path("models"),
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Load a saved LoRA/QLoRA adapter and score it on fresh utterances."""
    from peft import PeftModel

    load_dotenv()
    hf_token = os.environ.get("HF_TOKEN") or None
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        local_files_only = True
    if local_files_only:
        os.environ.setdefault("USE_HUB_KERNELS", "0")

    if not adapter_dir.exists():
        raise FileNotFoundError(f"Saved adapter directory not found: {adapter_dir}")

    dev_path = splits_dir / locale / "dev.jsonl"
    dev_rows = load_split_jsonl(dev_path)
    fresh_rows = load_split_jsonl(fresh_jsonl)

    base_model, tokenizer, resolved = _load_base_for_sft(
        model_id,
        load_in_4bit=load_in_4bit,
        local_models_dir=local_models_dir,
        local_files_only=local_files_only,
        hf_token=hf_token,
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()

    try:
        warmup_prompts = [
            format_sft_prompt(str(r["utt"]), locale)
            for r in dev_rows[: min(batch_size, len(dev_rows))]
        ]
        prompts = [format_sft_prompt(str(r["utt"]), locale) for r in fresh_rows]
        raw_gens, timing = generate_batched(
            model,
            tokenizer,
            prompts,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            warmup_prompts=warmup_prompts,
        )
        preds = [extract_first_json_line(g) for g in raw_gens]
        scores = score_predictions(fresh_rows, preds, strip_fences=True)
    finally:
        del model, base_model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    row_metrics = {
        "exact_match": float(scores["exact_match"]),
        "intent_accuracy": float(scores["intent_accuracy"]),
        "slot_micro_f1": float(scores["slot_micro_f1"]),
        "json_validity_rate": float(scores["json_validity_rate"]),
        "ms_per_1k_examples": float(timing["ms_per_1k_examples"]),
        "peak_vram_allocated_gib": float(timing["peak_vram_allocated_gib"]),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_prediction_rows(out_dir / f"{run_name}_predictions.jsonl", fresh_rows, preds, raw_gens)
    summary = {
        "name": run_name,
        "method": "qlora_4bit_r16" if load_in_4bit else "lora_bf16_r16",
        "model_id": model_id,
        "adapter_dir": str(adapter_dir),
        "resolved_source": resolved,
        "locale": locale,
        "hardware": "GPU" if torch.cuda.is_available() else "CPU",
        "n_fresh": len(fresh_rows),
        "seeds": [42],
        "metrics": aggregate_seed_metrics([row_metrics]),
        "per_seed": [row_metrics],
    }
    _write_json(out_dir / f"{run_name}_summary.json", summary)
    write_manifest(
        out_dir / f"{run_name}_manifest.json",
        run_name=f"fresh_{run_name}",
        phase="phase4_fresh_eval",
        model_id=model_id,
        seed=42,
        config={
            "run_name": run_name,
            "adapter_dir": str(adapter_dir),
            "load_in_4bit": load_in_4bit,
        },
        data_files=[fresh_jsonl],
    )
    return summary


def eval_encoder_fresh(
    *,
    model_id: str,
    run_name: str,
    splits_dir: Path,
    fresh_jsonl: Path,
    out_dir: Path,
    locale: str = "hi-IN",
    lr: float = 5e-5,
    epochs: int = 8,
    batch_size: int = 32,
    max_length: int = 128,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    local_models_dir: Path | None = Path("models"),
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Train encoder seeds with dev checkpoint selection and score on fresh utterances."""
    load_dotenv()
    hf_token = os.environ.get("HF_TOKEN") or None
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        local_files_only = True
    if local_files_only:
        os.environ.setdefault("USE_HUB_KERNELS", "0")

    train_path = splits_dir / locale / "train.jsonl"
    dev_path = splits_dir / locale / "dev.jsonl"
    train_rows = load_split_jsonl(train_path)
    dev_rows = load_split_jsonl(dev_path)
    fresh_rows = load_split_jsonl(fresh_jsonl)

    intent2id, id2intent, bio2id, id2bio = build_label_maps(train_rows)

    per_seed: list[dict[str, float]] = []
    seed42_preds: list[str] = []
    resolved_source = model_id

    for idx, seed in enumerate(seeds):
        _, test_scores, test_preds, test_timing, resolved_source = _train_single_encoder_seed(
            model_id=model_id,
            train_records=train_rows,
            dev_records=dev_rows,
            intent2id=intent2id,
            id2intent=id2intent,
            bio2id=bio2id,
            id2bio=id2bio,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
            max_length=max_length,
            seed=seed,
            local_models_dir=local_models_dir,
            local_files_only=local_files_only,
            hf_token=hf_token,
            test_records=fresh_rows,
        )
        assert test_scores is not None and test_preds is not None and test_timing is not None
        per_seed.append(
            {
                "seed": float(seed),
                "exact_match": float(test_scores["exact_match"]),
                "intent_accuracy": float(test_scores["intent_accuracy"]),
                "slot_micro_f1": float(test_scores["slot_micro_f1"]),
                "json_validity_rate": float(test_scores["json_validity_rate"]),
                "ms_per_1k_examples": float(test_timing["ms_per_1k_examples"]),
                "peak_vram_allocated_gib": float(test_timing["peak_vram_allocated_gib"]),
            }
        )
        if idx == 0:
            seed42_preds = test_preds

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_prediction_rows(
        out_dir / f"{run_name}_predictions_seed42.jsonl", fresh_rows, seed42_preds
    )
    summary = {
        "name": run_name,
        "method": "multilingual_encoder",
        "model_id": model_id,
        "resolved_source": resolved_source,
        "locale": locale,
        "hardware": "GPU" if torch.cuda.is_available() else "CPU",
        "n_fresh": len(fresh_rows),
        "seeds": list(seeds),
        "metrics": aggregate_seed_metrics(per_seed),
        "per_seed": per_seed,
    }
    _write_json(out_dir / f"{run_name}_summary.json", summary)
    write_manifest(
        out_dir / f"{run_name}_manifest.json",
        run_name=f"fresh_{run_name}",
        phase="phase4_fresh_eval",
        model_id=model_id,
        seed=seeds[0],
        config={"run_name": run_name, "lr": lr, "epochs": epochs, "seeds": list(seeds)},
        data_files=[train_path, fresh_jsonl],
    )
    return summary


def render_fresh_summary(out_dir: Path) -> tuple[Path, Path]:
    """Aggregate all ``*_summary.json`` files in ``out_dir`` into MD + JSON."""
    rows: list[dict[str, Any]] = []
    for path in sorted(out_dir.glob("*_summary.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))

    rows.sort(
        key=lambda r: float(r["metrics"]["exact_match"]["mean"]),
        reverse=True,
    )

    def _pct(stat: dict[str, Any]) -> str:
        n = int(stat.get("n", 1))
        m = float(stat["mean"]) * 100.0
        s = float(stat["std"]) * 100.0
        return f"{m:.2f}±{s:.2f}%" if n > 1 else f"{m:.2f}%"

    lines = [
        "# Fresh Hand-Labelled Hindi Evaluation (Decision A5, n = 61 / 60 Intents)",
        "",
        "| Run | Method | Model | Seeds | EM | Intent Acc | Slot F1 | JSON Valid "
        "| Latency ms/1k (HW) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        m = r["metrics"]
        ms = m["ms_per_1k_examples"]["mean"]
        lines.append(
            f"| `{r['name']}` | `{r['method']}` | `{r['model_id']}` | {len(r['seeds'])} "
            f"| {_pct(m['exact_match'])} | {_pct(m['intent_accuracy'])} "
            f"| {_pct(m['slot_micro_f1'])} | {_pct(m['json_validity_rate'])} "
            f"| {ms:.1f} ({r['hardware']}) |"
        )
    lines.append("")

    md_path = out_dir / "fresh_results.md"
    json_path = out_dir / "fresh_results.json"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    _write_json(json_path, rows)
    return md_path, json_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("classical", "prompting", "adapters", "encoder"):
        p = sub.add_parser(name)
        p.add_argument("--splits-dir", type=Path, default=Path("data/processed/massive-1.1"))
        p.add_argument(
            "--fresh-jsonl",
            type=Path,
            default=Path("data/hand_labelled/hi_IN_fresh.jsonl"),
        )
        p.add_argument("--out-dir", type=Path, default=Path("runs/phase4/fresh_eval"))
        p.add_argument("--locale", type=str, default="hi-IN")
        p.add_argument("--local-models-dir", type=Path, default=Path("models"))
        p.add_argument("--local-files-only", action="store_true")

    s = sub.add_parser("summarize")
    s.add_argument("--out-dir", type=Path, default=Path("runs/phase4/fresh_eval"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "classical":
        summary = eval_classical_fresh(
            splits_dir=args.splits_dir,
            fresh_jsonl=args.fresh_jsonl,
            out_dir=args.out_dir,
            locale=args.locale,
        )
        print(json.dumps(summary["metrics"], indent=2))
        return 0

    if args.command == "prompting":
        eval_prompting_fresh(
            model_id="meta-llama/Llama-3.2-3B",
            run_name="llama32_3b_zeroshot",
            splits_dir=args.splits_dir,
            fresh_jsonl=args.fresh_jsonl,
            out_dir=args.out_dir,
            locale=args.locale,
            k_shot=0,
            local_models_dir=args.local_models_dir,
            local_files_only=args.local_files_only,
        )
        eval_prompting_fresh(
            model_id="meta-llama/Llama-3.2-3B",
            run_name="llama32_3b_8shot",
            splits_dir=args.splits_dir,
            fresh_jsonl=args.fresh_jsonl,
            out_dir=args.out_dir,
            locale=args.locale,
            k_shot=8,
            local_models_dir=args.local_models_dir,
            local_files_only=args.local_files_only,
        )
        eval_prompting_fresh(
            model_id="Qwen/Qwen3-8B",
            run_name="qwen3_8b_4bit_8shot",
            splits_dir=args.splits_dir,
            fresh_jsonl=args.fresh_jsonl,
            out_dir=args.out_dir,
            locale=args.locale,
            k_shot=8,
            load_in_4bit=True,
            batch_size=8,
            local_models_dir=args.local_models_dir,
            local_files_only=args.local_files_only,
        )
        return 0

    if args.command == "adapters":
        for run_name, adir, q4 in (
            (
                "lora_r16_bilingual_seed42",
                Path("runs/phase3/final_lora_r16_bilingual/adapter_seed42"),
                False,
            ),
            ("lora_r16_hi_seed42", Path("runs/phase3/final_lora_r16_hi/adapter_seed42"), False),
            ("qlora_r16_hi_seed42", Path("runs/phase3/final_qlora_r16_hi/adapter_seed42"), True),
        ):
            eval_adapter_fresh(
                model_id="meta-llama/Llama-3.2-3B",
                adapter_dir=adir,
                run_name=run_name,
                splits_dir=args.splits_dir,
                fresh_jsonl=args.fresh_jsonl,
                out_dir=args.out_dir,
                locale=args.locale,
                load_in_4bit=q4,
                local_models_dir=args.local_models_dir,
                local_files_only=args.local_files_only,
            )
        return 0

    if args.command == "encoder":
        eval_encoder_fresh(
            model_id="FacebookAI/xlm-roberta-base",
            run_name="xlmr_base",
            splits_dir=args.splits_dir,
            fresh_jsonl=args.fresh_jsonl,
            out_dir=args.out_dir,
            locale=args.locale,
            local_models_dir=args.local_models_dir,
            local_files_only=args.local_files_only,
        )
        return 0

    md_path, json_path = render_fresh_summary(args.out_dir)
    print(f"Wrote {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
