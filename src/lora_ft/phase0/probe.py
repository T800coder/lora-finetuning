"""Phase 0 feasibility probe: tokenizer fertility, VRAM footprint, and 1-step smoke check."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from dotenv import load_dotenv

from lora_ft.data.massive import MassiveExample, load_massive_locale
from lora_ft.manifest import combined_sha256, sha256_file, write_manifest

DEFAULT_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-4B-Base",
    "meta-llama/Llama-3.2-1B",
    "meta-llama/Llama-3.2-3B",
    "google/gemma-3-1b-pt",
)

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def format_sft_prompt(utterance: str, locale: str) -> str:
    """Canonical SFT prompt template for intent + slot JSON extraction."""
    return (
        f"Extract intent and slots as JSON for this {locale} utterance.\n"
        f"Utterance: {utterance}\n"
        f"JSON:\n"
    )


def _percentile(sorted_vals: list[int], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil((pct / 100.0) * len(sorted_vals))) - 1))
    return float(sorted_vals[idx])


def _align_parallel_examples(
    hi_examples: list[MassiveExample],
    en_examples: list[MassiveExample],
    *,
    partition: str = "dev",
    max_examples: int | None = None,
) -> list[tuple[MassiveExample, MassiveExample]]:
    """Pair ``hi-IN`` and ``en-US`` examples from the same partition by ``id``."""
    hi_by_id = {ex.id: ex for ex in hi_examples if ex.partition == partition}
    en_by_id = {ex.id: ex for ex in en_examples if ex.partition == partition}
    common_ids = sorted(
        hi_by_id.keys() & en_by_id.keys(),
        key=lambda x: int(x) if x.isdigit() else x,
    )
    if max_examples is not None:
        common_ids = common_ids[:max_examples]
    return [(hi_by_id[eid], en_by_id[eid]) for eid in common_ids]


def _language_fertility_stats(
    tokenizer: Any,
    examples: list[MassiveExample],
    *,
    slot_format: str = "pairs",
) -> dict[str, Any]:
    raw_token_counts: list[int] = []
    full_seq_token_counts: list[int] = []
    word_counts: list[int] = []
    char_counts: list[int] = []

    for ex in examples:
        utt_ids = tokenizer.encode(ex.utt, add_special_tokens=False)
        raw_token_counts.append(len(utt_ids))
        word_counts.append(max(1, len(ex.utt.split())))
        char_counts.append(max(1, len(ex.utt)))

        full_text = format_sft_prompt(ex.utt, ex.locale) + ex.to_target_json(
            slot_format=slot_format
        )
        full_ids = tokenizer.encode(full_text, add_special_tokens=True)
        full_seq_token_counts.append(len(full_ids))

    total_tokens = sum(raw_token_counts)
    total_words = sum(word_counts)
    total_chars = sum(char_counts)
    sorted_raw = sorted(raw_token_counts)
    sorted_full = sorted(full_seq_token_counts)

    return {
        "num_examples": len(examples),
        "total_utt_tokens": total_tokens,
        "tokens_per_utt_mean": (
            round(statistics.fmean(raw_token_counts), 3) if raw_token_counts else 0.0
        ),
        "tokens_per_utt_p95": _percentile(sorted_raw, 95.0),
        "tokens_per_utt_max": max(raw_token_counts) if raw_token_counts else 0,
        "tokens_per_word": round(total_tokens / total_words, 4) if total_words else 0.0,
        "tokens_per_char": round(total_tokens / total_chars, 4) if total_chars else 0.0,
        "sft_seq_tokens_mean": round(statistics.fmean(full_seq_token_counts), 3)
        if full_seq_token_counts
        else 0.0,
        "sft_seq_tokens_p95": _percentile(sorted_full, 95.0),
        "sft_seq_tokens_max": max(full_seq_token_counts) if full_seq_token_counts else 0,
    }


def compute_tokenizer_fertility(
    tokenizer: Any,
    paired_examples: list[tuple[MassiveExample, MassiveExample]],
    *,
    slot_format: str = "pairs",
) -> dict[str, Any]:
    """Compare tokenizer fertility on parallel ``hi-IN`` vs ``en-US`` utterances."""
    hi_list = [hi for hi, _ in paired_examples]
    en_list = [en for _, en in paired_examples]
    hi_stats = _language_fertility_stats(tokenizer, hi_list, slot_format=slot_format)
    en_stats = _language_fertility_stats(tokenizer, en_list, slot_format=slot_format)

    en_total = en_stats["total_utt_tokens"]
    hi_to_en_ratio = round(hi_stats["total_utt_tokens"] / en_total, 4) if en_total else None

    return {
        "hi-IN": hi_stats,
        "en-US": en_stats,
        "hi_to_en_utt_token_ratio": hi_to_en_ratio,
        "hi_to_en_word_fertility_ratio": (
            round(hi_stats["tokens_per_word"] / en_stats["tokens_per_word"], 4)
            if en_stats["tokens_per_word"]
            else None
        ),
    }


def _resolve_model_source(model_id: str, local_models_dir: Path | None) -> str:
    """Use pre-staged local directory ``<local_models_dir>/<slug>`` if it exists."""
    if local_models_dir is not None:
        slug = model_id.replace("/", "--")
        short_name = model_id.rsplit("/", maxsplit=1)[-1]
        for candidate in (local_models_dir / slug, local_models_dir / short_name):
            if candidate.exists() and (candidate / "config.json").exists():
                return str(candidate)
    return model_id


def _build_smoke_batch(
    tokenizer: Any,
    examples: list[MassiveExample],
    *,
    batch_size: int = 4,
    max_length: int = 256,
    slot_format: str = "pairs",
) -> dict[str, torch.Tensor]:
    """Create a padded SFT micro-batch with prompt tokens masked to -100."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos_id = tokenizer.eos_token_id
    input_id_rows: list[list[int]] = []
    label_rows: list[list[int]] = []

    for ex in examples[:batch_size]:
        prompt = format_sft_prompt(ex.utt, ex.locale)
        target = ex.to_target_json(slot_format=slot_format)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        target_ids = tokenizer.encode(target, add_special_tokens=False)
        if eos_id is not None:
            target_ids = target_ids + [eos_id]

        full_ids = (prompt_ids + target_ids)[:max_length]
        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = ([-100] * prompt_len) + full_ids[prompt_len:]
        # Guarantee at least one supervised token in smoke check
        if all(lbl == -100 for lbl in labels) and labels:
            labels[-1] = full_ids[-1]
        input_id_rows.append(full_ids)
        label_rows.append(labels)

    seq_len = max(len(row) for row in input_id_rows)
    pad_id = int(tokenizer.pad_token_id)

    padded_ids: list[list[int]] = []
    padded_masks: list[list[int]] = []
    padded_labels: list[list[int]] = []
    for ids, lbls in zip(input_id_rows, label_rows, strict=True):
        pad_len = seq_len - len(ids)
        padded_ids.append(ids + [pad_id] * pad_len)
        padded_masks.append([1] * len(ids) + [0] * pad_len)
        padded_labels.append(lbls + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(padded_masks, dtype=torch.long),
        "labels": torch.tensor(padded_labels, dtype=torch.long),
    }


def _matching_linear_targets(model: torch.nn.Module, candidates: tuple[str, ...]) -> list[str]:
    cand_set = set(candidates)
    found = {
        name.rsplit(".", maxsplit=1)[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and name.rsplit(".", maxsplit=1)[-1] in cand_set
    }
    return sorted(found)


def _smoke_train_lora_variant(
    model_source: str,
    tokenizer: Any,
    batch: dict[str, torch.Tensor],
    *,
    use_qlora: bool,
    lora_r: int,
    lora_alpha: int,
    local_files_only: bool,
    hf_token: str | None,
) -> dict[str, Any]:
    """Load model on CUDA in bf16 or 4-bit NF4, attach LoRA, and run a 1-step training check."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    load_kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
        "token": hf_token,
        "device_map": {"": 0},
    }
    if use_qlora:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["torch_dtype"] = torch.bfloat16
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_source, **load_kwargs)
    torch.cuda.synchronize()
    load_sec = time.perf_counter() - t_load0
    load_alloc_gib = torch.cuda.memory_allocated() / (1024**3)

    if use_qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    targets = _matching_linear_targets(model, DEFAULT_LORA_TARGET_MODULES)
    if not targets:
        raise RuntimeError(f"No standard attention/MLP linear targets found in {model_source}")

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()

    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())

    gpu_batch = {k: v.to("cuda") for k, v in batch.items()}
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=2e-4,
    )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_step0 = time.perf_counter()
    outputs = peft_model(**gpu_batch)
    loss = outputs.loss
    loss.backward()
    has_lora_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all().item()
        for n, p in peft_model.named_parameters()
        if p.requires_grad and "lora_" in n
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t_step0) * 1000.0
    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
    peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024**3)
    loss_val = float(loss.detach().cpu().item())

    del optimizer, outputs, loss, gpu_batch, peft_model, model
    gc.collect()
    torch.cuda.empty_cache()

    if not math.isfinite(loss_val) or not has_lora_grad:
        raise RuntimeError(
            f"Smoke check failed: loss={loss_val}, has_lora_grad={has_lora_grad}"
        )

    return {
        "status": "ok",
        "mode": "qlora_4bit_nf4" if use_qlora else "lora_bf16",
        "target_modules": targets,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 4) if total_params else 0.0,
        "load_time_sec": round(load_sec, 2),
        "load_vram_gib": round(load_alloc_gib, 3),
        "peak_vram_allocated_gib": round(peak_alloc_gib, 3),
        "peak_vram_reserved_gib": round(peak_reserved_gib, 3),
        "smoke_step_time_ms": round(step_ms, 2),
        "smoke_loss": round(loss_val, 4),
        "batch_size": int(batch["input_ids"].shape[0]),
        "seq_len": int(batch["input_ids"].shape[1]),
    }


def _probe_single_model(
    model_id: str,
    paired_dev: list[tuple[MassiveExample, MassiveExample]],
    train_hi: list[MassiveExample],
    *,
    local_models_dir: Path | None,
    local_files_only: bool,
    hf_token: str | None,
    tokenizer_only: bool,
    lora_r: int,
    lora_alpha: int,
    smoke_batch_size: int,
    smoke_max_length: int,
    slot_format: str,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    model_source = _resolve_model_source(model_id, local_models_dir)
    result: dict[str, Any] = {
        "model_id": model_id,
        "resolved_source": model_source,
        "status": "pending",
    }

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_source,
            local_files_only=local_files_only,
            token=hf_token,
        )
    except Exception as exc:
        result["status"] = "blocked_load_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    result["vocab_size"] = len(tokenizer)
    result["fertility"] = compute_tokenizer_fertility(
        tokenizer, paired_dev, slot_format=slot_format
    )

    if tokenizer_only or not torch.cuda.is_available():
        result["status"] = "tokenizer_only" if tokenizer_only else "no_cuda_skipped_gpu_smoke"
        return result

    batch = _build_smoke_batch(
        tokenizer,
        train_hi,
        batch_size=smoke_batch_size,
        max_length=smoke_max_length,
        slot_format=slot_format,
    )

    try:
        result["lora_bf16"] = _smoke_train_lora_variant(
            model_source,
            tokenizer,
            batch,
            use_qlora=False,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            local_files_only=local_files_only,
            hf_token=hf_token,
        )
    except Exception as exc:
        result["lora_bf16"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    try:
        import bitsandbytes  # noqa: F401

        result["qlora_4bit"] = _smoke_train_lora_variant(
            model_source,
            tokenizer,
            batch,
            use_qlora=True,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            local_files_only=local_files_only,
            hf_token=hf_token,
        )
    except ImportError:
        result["qlora_4bit"] = {"status": "skipped", "error": "bitsandbytes not installed"}
    except Exception as exc:
        result["qlora_4bit"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    bf16_ok = result["lora_bf16"].get("status") == "ok"
    qlora_ok = result["qlora_4bit"].get("status") == "ok"
    result["status"] = "ok" if (bf16_ok or qlora_ok) else "gpu_smoke_failed"
    return result


def _render_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 0 Feasibility Probe Summary",
        "",
        f"- Dataset hash (`hi-IN` + `en-US`): `{report['data_hash']}`",
        f"- Parallel `dev` examples evaluated for fertility: `{report['num_paired_dev_examples']}`",
        f"- Slot JSON format evaluated: `{report['slot_format']}`",
        f"- CUDA available: `{report['cuda_available']}`",
        "",
        "## Tokenizer Fertility (`hi-IN` vs `en-US`) & GPU Smoke Check",
        "",
        "| Model | Status | hi tok/utt | en tok/utt | hi/en ratio "
        "| bf16 peak VRAM (GiB) | 4-bit peak VRAM (GiB) | bf16 step (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in report["models"]:
        fert = m.get("fertility", {})
        hi_tok = fert.get("hi-IN", {}).get("tokens_per_utt_mean", "-")
        en_tok = fert.get("en-US", {}).get("tokens_per_utt_mean", "-")
        ratio = fert.get("hi_to_en_utt_token_ratio", "-")
        bf16 = m.get("lora_bf16", {})
        qlora = m.get("qlora_4bit", {})
        bf16_vram = bf16.get("peak_vram_allocated_gib", bf16.get("status", "-"))
        qlora_vram = qlora.get("peak_vram_allocated_gib", qlora.get("status", "-"))
        step_ms = bf16.get("smoke_step_time_ms", "-")
        lines.append(
            f"| `{m['model_id']}` | `{m['status']}` | {hi_tok} | {en_tok} | {ratio} | "
            f"{bf16_vram} | {qlora_vram} | {step_ms} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_phase0_probe(
    *,
    data_dir: Path,
    out_dir: Path,
    models: tuple[str, ...] = DEFAULT_MODELS,
    local_models_dir: Path | None = None,
    local_files_only: bool = False,
    tokenizer_only: bool = False,
    require_cuda: bool = False,
    max_dev_examples: int | None = None,
    lora_r: int = 16,
    lora_alpha: int = 32,
    smoke_batch_size: int = 4,
    smoke_max_length: int = 256,
    slot_format: str = "pairs",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Phase 0 fertility + VRAM + 1-step smoke check across shortlisted base models."""
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required (--require-cuda) but torch.cuda.is_available() is False. "
            "Check PyTorch CUDA build vs NVIDIA driver version."
        )

    load_dotenv()
    hf_token = os.environ.get("HF_TOKEN") or None
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        local_files_only = True
    if local_files_only:
        os.environ.setdefault("USE_HUB_KERNELS", "0")

    torch.manual_seed(seed)
    hi_path = data_dir / "hi-IN.jsonl"
    en_path = data_dir / "en-US.jsonl"
    hi_examples = load_massive_locale(hi_path)
    en_examples = load_massive_locale(en_path)

    paired_dev = _align_parallel_examples(
        hi_examples, en_examples, partition="dev", max_examples=max_dev_examples
    )
    train_hi = [ex for ex in hi_examples if ex.partition == "train"]

    model_results: list[dict[str, Any]] = []
    for model_id in models:
        res = _probe_single_model(
            model_id,
            paired_dev,
            train_hi,
            local_models_dir=local_models_dir,
            local_files_only=local_files_only,
            hf_token=hf_token,
            tokenizer_only=tokenizer_only,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            smoke_batch_size=smoke_batch_size,
            smoke_max_length=smoke_max_length,
            slot_format=slot_format,
        )
        model_results.append(res)

    data_hashes = {"hi-IN.jsonl": sha256_file(hi_path), "en-US.jsonl": sha256_file(en_path)}
    agg_hash = combined_sha256(data_hashes)

    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "phase": "phase0",
        "data_hash": agg_hash,
        "num_paired_dev_examples": len(paired_dev),
        "slot_format": slot_format,
        "cuda_available": bool(torch.cuda.is_available()),
        "models": model_results,
    }

    report_path = out_dir / "phase0_report.json"
    summary_path = out_dir / "phase0_summary.md"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary_path.write_text(_render_markdown_summary(report), encoding="utf-8")

    write_manifest(
        out_dir / "manifest.json",
        run_name="phase0_probe",
        phase="P0",
        model_id=",".join(models),
        config={
            "models": list(models),
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "smoke_batch_size": smoke_batch_size,
            "smoke_max_length": smoke_max_length,
            "slot_format": slot_format,
            "tokenizer_only": tokenizer_only,
            "require_cuda": require_cuda,
            "local_files_only": local_files_only,
        },
        seed=seed,
        data_files=[hi_path, en_path],
        data_base_dir=data_dir,
        data_hash=agg_hash,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 0 model feasibility probes.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/massive-1.1"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase0"))
    parser.add_argument("--local-models-dir", type=Path, default=Path("models"))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--tokenizer-only", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--max-dev-examples", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--smoke-batch-size", type=int, default=4)
    parser.add_argument("--smoke-max-length", type=int, default=256)
    parser.add_argument("--slot-format", choices=("pairs", "dict"), default="pairs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg: dict[str, Any] = {}
    if args.config is not None and args.config.exists():
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}

    models = tuple(args.models or cfg.get("models") or DEFAULT_MODELS)
    report = run_phase0_probe(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        models=models,
        local_models_dir=args.local_models_dir,
        local_files_only=args.local_files_only,
        tokenizer_only=args.tokenizer_only,
        require_cuda=args.require_cuda,
        max_dev_examples=args.max_dev_examples,
        lora_r=int(cfg.get("lora_r", args.lora_r)),
        lora_alpha=int(cfg.get("lora_alpha", args.lora_alpha)),
        smoke_batch_size=int(cfg.get("smoke_batch_size", args.smoke_batch_size)),
        smoke_max_length=int(cfg.get("smoke_max_length", args.smoke_max_length)),
        slot_format=str(cfg.get("slot_format", args.slot_format)),
        seed=int(cfg.get("seed", args.seed)),
    )
    print(_render_markdown_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
