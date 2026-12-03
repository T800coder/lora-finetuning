"""Phase 2B zero-shot and few-shot prompting baselines (Requirements R2, B5, R4, R5)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv

from lora_ft.data.splits import load_split_jsonl
from lora_ft.eval.metrics import aggregate_seed_metrics, score_predictions
from lora_ft.manifest import combined_sha256, sha256_file, write_manifest
from lora_ft.phase0.probe import _resolve_model_source

DEFAULT_FEW_SHOT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)


def build_prompt_header(intents: Sequence[str], locale: str) -> str:
    """Build concise schema + valid intent list instruction."""
    intent_list = ", ".join(sorted(set(intents)))
    return (
        f"Extract the intent and entity slots as compact JSON for each {locale} utterance.\n"
        'Output format: {"intent": "<intent>", "slots": [["<slot_type>", "<value>"], ...]}\n'
        f"Valid intents: {intent_list}\n\n"
    )


def sample_few_shot_demos(
    train_records: Sequence[dict[str, Any]],
    *,
    k: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically sample ``k`` diverse few-shot demonstrations from ``train``."""
    if k <= 0 or not train_records:
        return []

    rng = random.Random(seed)
    indices = list(range(len(train_records)))
    rng.shuffle(indices)

    selected: list[dict[str, Any]] = []
    seen_intents: set[str] = set()

    # Ensure at least one zero-slot and one multi-slot example when available.
    for want_multi in (True, False):
        if len(selected) >= k:
            break
        for idx in indices:
            rec = train_records[idx]
            intent = str(rec["intent"])
            if intent in seen_intents:
                continue
            num_slots = len(rec.get("slots", ()))
            if (want_multi and num_slots >= 2) or (not want_multi and num_slots == 0):
                selected.append(rec)
                seen_intents.add(intent)
                break

    # Fill remaining slots with distinct-intent examples first.
    for idx in indices:
        if len(selected) >= k:
            break
        rec = train_records[idx]
        intent = str(rec["intent"])
        if intent not in seen_intents:
            selected.append(rec)
            seen_intents.add(intent)

    # Fallback if fewer than k distinct intents exist in train_records.
    if len(selected) < k:
        chosen_ids = {id(r) for r in selected}
        for idx in indices:
            if len(selected) >= k:
                break
            rec = train_records[idx]
            if id(rec) not in chosen_ids:
                selected.append(rec)
                chosen_ids.add(id(rec))

    return selected[:k]


def format_prompt(
    utt: str,
    *,
    locale: str,
    intents: Sequence[str],
    demos: Sequence[dict[str, Any]],
) -> str:
    """Format a zero-shot or k-shot completion prompt ending with ``JSON:\\n``."""
    parts = [build_prompt_header(intents, locale)]
    for demo in demos:
        parts.append(f"Utterance: {demo['utt']}\nJSON:\n{demo['target_json']}\n\n")
    parts.append(f"Utterance: {utt}\nJSON:\n")
    return "".join(parts)


def extract_first_json_line(raw_gen: str) -> str:
    """Extract the first generated JSON object/line from raw completion output."""
    text = raw_gen.strip()
    if not text:
        return ""
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()

    first_line = ""
    for line in text.splitlines():
        s = line.strip()
        if s:
            first_line = s
            break
    if not first_line:
        return ""

    try:
        json.loads(first_line)
        return first_line
    except json.JSONDecodeError:
        pass

    # Fallback: extract balanced {...} block if the model emitted multi-line JSON.
    start = text.find("{")
    if start != -1:
        depth = 0
        in_str = False
        escaped = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_str:
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[start : idx + 1].strip()
    return first_line


def generate_batched(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 96,
    warmup_prompts: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Run left-padded greedy batched generation and measure latency + peak VRAM."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    device = next(model.parameters()).device
    is_cuda = device.type == "cuda"

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": int(tokenizer.pad_token_id),
        "eos_token_id": int(tokenizer.eos_token_id)
        if tokenizer.eos_token_id is not None
        else int(tokenizer.pad_token_id),
        "stop_strings": ["\n\n", "\nUtterance:"],
        "tokenizer": tokenizer,
    }
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    def _run_batch(batch_prompts: Sequence[str]) -> list[str]:
        enc = tokenizer(
            list(batch_prompts),
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        input_len = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            out_ids = model.generate(**enc, **gen_kwargs)
        gen_only = out_ids[:, input_len:]
        return [
            str(txt) for txt in tokenizer.batch_decode(gen_only, skip_special_tokens=True)
        ]

    if warmup_prompts:
        _ = _run_batch(warmup_prompts[: min(batch_size, len(warmup_prompts))])

    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    raw_outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        raw_outputs.extend(_run_batch(prompts[start : start + batch_size]))
    if is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    n = max(1, len(prompts))
    peak_gib = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if is_cuda else 0.0
    )
    timing = {
        "inference_sec": round(elapsed, 3),
        "ms_per_1k_examples": round((elapsed / n) * 1000.0 * 1000.0, 2),
        "examples_per_sec": round(n / max(1e-9, elapsed), 3),
        "peak_vram_allocated_gib": peak_gib,
    }
    return raw_outputs, timing


def _load_lm_and_tokenizer(
    model_id: str,
    *,
    local_models_dir: Path | None,
    load_in_4bit: bool,
    local_files_only: bool,
    hf_token: str | None,
) -> tuple[Any, Any, str]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    resolved = _resolve_model_source(model_id, local_models_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        resolved,
        local_files_only=local_files_only,
        token=hf_token,
    )
    load_kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
        "token": hf_token,
        "device_map": {"": 0} if torch.cuda.is_available() else "cpu",
        "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    }
    if load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(resolved, **load_kwargs)
    model.eval()
    return model, tokenizer, resolved


def run_prompting_baseline(
    *,
    model_id: str,
    splits_dir: Path,
    out_dir: Path,
    locales: tuple[str, ...] = ("hi-IN", "en-US"),
    k_shot: int = 0,
    seeds: tuple[int, ...] = DEFAULT_FEW_SHOT_SEEDS,
    batch_size: int = 32,
    max_new_tokens: int = 96,
    load_in_4bit: bool = False,
    local_models_dir: Path | None = Path("models"),
    local_files_only: bool = False,
    max_test_examples: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Run zero-shot or few-shot prompting on ``test`` across locales and seeds."""
    load_dotenv()
    hf_token = os.environ.get("HF_TOKEN") or None
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        local_files_only = True
    if local_files_only:
        os.environ.setdefault("USE_HUB_KERNELS", "0")

    effective_seeds = (seeds[0],) if k_shot == 0 else tuple(seeds)
    model, tokenizer, resolved_source = _load_lm_and_tokenizer(
        model_id,
        local_models_dir=local_models_dir,
        load_in_4bit=load_in_4bit,
        local_files_only=local_files_only,
        hf_token=hf_token,
    )

    summaries: dict[str, dict[str, Any]] = {}
    try:
        for locale in locales:
            locale_dir = splits_dir / locale
            train_path = locale_dir / "train.jsonl"
            dev_path = locale_dir / "dev.jsonl"
            test_path = locale_dir / "test.jsonl"

            train_records = load_split_jsonl(train_path)
            dev_records = load_split_jsonl(dev_path)
            test_records = load_split_jsonl(test_path)
            if max_test_examples is not None:
                test_records = test_records[:max_test_examples]

            intents = sorted({str(r["intent"]) for r in train_records})

            full_seed_metrics: list[dict[str, float]] = []
            unseen_seed_metrics: list[dict[str, float]] = []
            timings: list[dict[str, float]] = []
            first_seed_rows: list[dict[str, Any]] = []

            for seed_idx, seed in enumerate(effective_seeds):
                demos = sample_few_shot_demos(train_records, k=k_shot, seed=seed)
                warmup_prompts = [
                    format_prompt(
                        str(r["utt"]), locale=locale, intents=intents, demos=demos
                    )
                    for r in dev_records[: min(batch_size, len(dev_records))]
                ]
                prompts = [
                    format_prompt(
                        str(r["utt"]), locale=locale, intents=intents, demos=demos
                    )
                    for r in test_records
                ]

                raw_gens, timing = generate_batched(
                    model,
                    tokenizer,
                    prompts,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                    warmup_prompts=warmup_prompts,
                )
                pred_lines = [extract_first_json_line(g) for g in raw_gens]
                scores = score_predictions(test_records, pred_lines, strip_fences=True)

                timings.append(timing)
                full_seed_metrics.append(
                    {
                        "json_validity_rate": float(scores["json_validity_rate"]),
                        "intent_accuracy": float(scores["intent_accuracy"]),
                        "slot_precision": float(scores["slot_precision"]),
                        "slot_recall": float(scores["slot_recall"]),
                        "slot_micro_f1": float(scores["slot_micro_f1"]),
                        "exact_match": float(scores["exact_match"]),
                        "strict_ordered_exact_match": float(
                            scores["strict_ordered_exact_match"]
                        ),
                    }
                )
                unseen = scores["dedup_unseen"]
                unseen_seed_metrics.append(
                    {
                        "intent_accuracy": float(unseen["intent_accuracy"]),
                        "slot_micro_f1": float(unseen["slot_micro_f1"]),
                        "exact_match": float(unseen["exact_match"]),
                    }
                )

                if seed_idx == 0:
                    first_seed_rows = [
                        {
                            "id": gold["id"],
                            "utt": gold["utt"],
                            "gold": json.loads(gold["target_json"]),
                            "pred_line": pred_line,
                            "raw_gen": raw_gen,
                        }
                        for gold, pred_line, raw_gen in zip(
                            test_records, pred_lines, raw_gens, strict=True
                        )
                    ]

            loc_out = out_dir / locale
            loc_out.mkdir(parents=True, exist_ok=True)
            summary = {
                "method": f"{'qlora4bit_' if load_in_4bit else 'bf16_'}{k_shot}shot",
                "model_id": model_id,
                "resolved_source": resolved_source,
                "locale": locale,
                "k_shot": k_shot,
                "load_in_4bit": load_in_4bit,
                "deterministic_greedy": k_shot == 0,
                "seeds": list(effective_seeds),
                "n_test": len(test_records),
                "n_test_dedup_unseen": sum(
                    1 for r in test_records if not r.get("in_train_exact", False)
                ),
                "test_full": aggregate_seed_metrics(full_seed_metrics),
                "test_dedup_unseen": aggregate_seed_metrics(unseen_seed_metrics),
                "timing_gpu": aggregate_seed_metrics(timings),
            }
            (loc_out / "test_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            preds_path = loc_out / f"test_predictions_seed{effective_seeds[0]}.jsonl"
            with preds_path.open("w", encoding="utf-8") as f:
                for row in first_seed_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            data_files = [train_path, dev_path, test_path]
            data_hashes = {p.name: sha256_file(p) for p in data_files}
            write_manifest(
                loc_out / "manifest.json",
                run_name=f"prompting_{k_shot}shot_{locale}",
                phase="P2B",
                model_id=model_id,
                config={
                    "locale": locale,
                    "k_shot": k_shot,
                    "load_in_4bit": load_in_4bit,
                    "batch_size": batch_size,
                    "max_new_tokens": max_new_tokens,
                    "seeds": list(effective_seeds),
                },
                seed=int(np.mean(effective_seeds)),
                data_files=data_files,
                data_base_dir=locale_dir,
                data_hash=combined_sha256(data_hashes),
            )
            summaries[locale] = summary
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2B zero/few-shot prompting baseline.")
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/massive-1.1"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--locales", nargs="+", default=["hi-IN", "en-US"])
    parser.add_argument("--k-shot", type=int, default=0)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_FEW_SHOT_SEEDS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--local-models-dir", type=Path, default=Path("models"))
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-test-examples", type=int, default=None)
    args = parser.parse_args(argv)

    summaries = run_prompting_baseline(
        model_id=args.model_id,
        splits_dir=args.splits_dir,
        out_dir=args.out_dir,
        locales=tuple(args.locales),
        k_shot=args.k_shot,
        seeds=tuple(args.seeds),
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        load_in_4bit=args.load_in_4bit,
        local_models_dir=args.local_models_dir,
        local_files_only=args.local_files_only,
        max_test_examples=args.max_test_examples,
    )
    for loc, s in summaries.items():
        em = s["test_full"]["exact_match"]
        ia = s["test_full"]["intent_accuracy"]
        f1 = s["test_full"]["slot_micro_f1"]
        jv = s["test_full"]["json_validity_rate"]
        ms1k = s["timing_gpu"]["ms_per_1k_examples"]
        print(
            f"[{args.model_id} k={args.k_shot} {loc}] "
            f"EM={em['mean']*100:.2f}±{em['std']*100:.2f}% | "
            f"Intent={ia['mean']*100:.2f}% | SlotF1={f1['mean']*100:.2f}% | "
            f"JSON={jv['mean']*100:.1f}% | GPU={ms1k['mean']:.1f} ms/1k"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
