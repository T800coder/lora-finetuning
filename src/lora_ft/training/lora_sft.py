"""Phase 3 LoRA & QLoRA supervised fine-tuning for intent + slot JSON extraction."""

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
from torch.utils.data import DataLoader, Dataset

from lora_ft.baselines.prompting import extract_first_json_line, generate_batched
from lora_ft.data.splits import load_split_jsonl
from lora_ft.eval.metrics import aggregate_seed_metrics, score_predictions
from lora_ft.manifest import combined_sha256, sha256_file, write_manifest
from lora_ft.phase0.probe import (
    DEFAULT_LORA_TARGET_MODULES,
    _matching_linear_targets,
    _resolve_model_source,
    format_sft_prompt,
)

DEFAULT_SWEEP_SEEDS: tuple[int, ...] = (42, 43, 44)
DEFAULT_FINAL_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)


class SFTDataset(Dataset[dict[str, list[int]]]):
    """Tokenized SFT dataset with prompt tokens masked to -100 in labels."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        tokenizer: Any,
        *,
        max_length: int = 256,
    ) -> None:
        eos_id = tokenizer.eos_token_id
        self.samples: list[dict[str, list[int]]] = []
        for rec in records:
            locale = str(rec.get("locale", "hi-IN"))
            prompt = format_sft_prompt(str(rec["utt"]), locale)
            target = str(rec["target_json"])

            prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=True))
            target_ids = list(tokenizer.encode(target, add_special_tokens=False))
            if eos_id is not None:
                target_ids.append(int(eos_id))

            full_ids = (prompt_ids + target_ids)[:max_length]
            prompt_len = min(len(prompt_ids), len(full_ids))
            labels = ([-100] * prompt_len) + full_ids[prompt_len:]
            self.samples.append({"input_ids": full_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def collate_sft_batch(
    batch: Sequence[dict[str, list[int]]],
    *,
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Right-pad variable-length SFT sequences and mask pad labels with -100."""
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[list[int]] = []

    for item in batch:
        ids = item["input_ids"]
        lbls = item["labels"]
        pad_len = max_len - len(ids)
        input_ids.append(ids + [pad_token_id] * pad_len)
        attention_mask.append([1] * len(ids) + [0] * pad_len)
        labels.append(lbls + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_base_for_sft(
    model_id: str,
    *,
    load_in_4bit: bool,
    local_models_dir: Path | None,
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
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    is_cuda = torch.cuda.is_available()
    load_kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
        "token": hf_token,
        "device_map": {"": 0} if is_cuda else "cpu",
        "torch_dtype": torch.bfloat16 if is_cuda else torch.float32,
    }
    if load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(resolved, **load_kwargs)
    return model, tokenizer, resolved


def _train_single_lora_seed(
    *,
    model_id: str,
    train_records: Sequence[dict[str, Any]],
    dev_by_locale: dict[str, list[dict[str, Any]]],
    test_by_locale: dict[str, list[dict[str, Any]]] | None,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    load_in_4bit: bool,
    epochs: int,
    lr: float,
    batch_size: int,
    grad_accum: int,
    max_length: int,
    eval_batch_size: int,
    max_new_tokens: int,
    seed: int,
    local_models_dir: Path | None,
    local_files_only: bool,
    hf_token: str | None,
    save_adapter_dir: Path | None = None,
) -> dict[str, Any]:
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        prepare_model_for_kbit_training,
        set_peft_model_state_dict,
    )
    from transformers import get_cosine_schedule_with_warmup

    _set_seed(seed)
    is_cuda = torch.cuda.is_available()

    base_model, tokenizer, resolved = _load_base_for_sft(
        model_id,
        load_in_4bit=load_in_4bit,
        local_models_dir=local_models_dir,
        local_files_only=local_files_only,
        hf_token=hf_token,
    )
    if load_in_4bit:
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=False)

    targets = _matching_linear_targets(base_model, DEFAULT_LORA_TARGET_MODULES)
    if not targets:
        raise RuntimeError(f"No standard attention/MLP linear targets found in {resolved}")

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    train_ds = SFTDataset(train_records, tokenizer, max_length=max_length)
    pad_id = int(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_sft_batch(b, pad_token_id=pad_id),
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    updates_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_updates = max(1, updates_per_epoch * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.06 * total_updates)),
        num_training_steps=total_updates,
    )

    device = next(model.parameters()).device
    best_dev_em = -1.0
    best_dev_by_loc: dict[str, dict[str, Any]] = {}
    best_adapter_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    t_train0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tokenizer.padding_side = "right"
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            gpu_batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**gpu_batch).loss / grad_accum
            loss.backward()

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # Evaluate dev set at epoch end
        model.eval()
        epoch_dev_scores: dict[str, dict[str, Any]] = {}
        em_values: list[float] = []
        for loc, dev_rows in dev_by_locale.items():
            prompts = [format_sft_prompt(str(r["utt"]), loc) for r in dev_rows]
            raw_gens, _ = generate_batched(
                model,
                tokenizer,
                prompts,
                batch_size=eval_batch_size,
                max_new_tokens=max_new_tokens,
            )
            preds = [extract_first_json_line(g) for g in raw_gens]
            sc = score_predictions(dev_rows, preds, strip_fences=True)
            epoch_dev_scores[loc] = sc
            em_values.append(float(sc["exact_match"]))

        mean_dev_em = float(np.mean(em_values))
        if mean_dev_em > best_dev_em:
            best_dev_em = mean_dev_em
            best_dev_by_loc = epoch_dev_scores
            best_epoch = epoch
            best_adapter_state = {
                k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
            }

    train_sec = round(time.perf_counter() - t_train0, 3)
    train_peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if is_cuda else 0.0

    if best_adapter_state is not None:
        set_peft_model_state_dict(model, best_adapter_state)
    if save_adapter_dir is not None:
        save_adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_adapter_dir))

    test_results_by_loc: dict[str, dict[str, Any]] = {}
    if test_by_locale is not None:
        model.eval()
        for loc, test_rows in test_by_locale.items():
            dev_rows = dev_by_locale[loc]
            warmup_prompts = [
                format_sft_prompt(str(r["utt"]), loc)
                for r in dev_rows[: min(eval_batch_size, len(dev_rows))]
            ]
            test_prompts = [format_sft_prompt(str(r["utt"]), loc) for r in test_rows]
            raw_gens, timing = generate_batched(
                model,
                tokenizer,
                test_prompts,
                batch_size=eval_batch_size,
                max_new_tokens=max_new_tokens,
                warmup_prompts=warmup_prompts,
            )
            pred_lines = [extract_first_json_line(g) for g in raw_gens]
            scores = score_predictions(test_rows, pred_lines, strip_fences=True)
            test_results_by_loc[loc] = {
                "scores": scores,
                "timing": timing,
                "pred_lines": pred_lines,
                "raw_gens": raw_gens,
            }

    del model, base_model, tokenizer, optimizer, scheduler, best_adapter_state
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    return {
        "resolved_source": resolved,
        "target_modules": targets,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 4) if total_params else 0.0,
        "best_epoch": best_epoch,
        "train_sec": train_sec,
        "train_peak_vram_gib": train_peak_gib,
        "dev_by_locale": best_dev_by_loc,
        "test_by_locale": test_results_by_loc,
    }


def run_lora_sft(
    *,
    model_id: str,
    splits_dir: Path,
    out_dir: Path,
    train_locales: tuple[str, ...] = ("hi-IN",),
    eval_locales: tuple[str, ...] = ("hi-IN",),
    train_split: str = "train",
    lora_r: int = 16,
    lora_alpha: int | None = None,
    lora_dropout: float = 0.05,
    load_in_4bit: bool = False,
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 4,
    grad_accum: int = 4,
    max_length: int = 256,
    eval_batch_size: int = 64,
    max_new_tokens: int = 96,
    seeds: tuple[int, ...] = DEFAULT_SWEEP_SEEDS,
    eval_test: bool = False,
    local_models_dir: Path | None = Path("models"),
    local_files_only: bool = False,
    max_train_examples: int | None = None,
    max_eval_examples: int | None = None,
) -> dict[str, Any]:
    """Run multi-seed LoRA or QLoRA SFT with dev checkpoint selection and optional test eval."""
    load_dotenv()
    hf_token = os.environ.get("HF_TOKEN") or None
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        local_files_only = True
    if local_files_only:
        os.environ.setdefault("USE_HUB_KERNELS", "0")

    resolved_alpha = lora_alpha if lora_alpha is not None else 2 * lora_r

    train_records: list[dict[str, Any]] = []
    data_files: list[Path] = []
    for loc in train_locales:
        t_path = splits_dir / loc / f"{train_split}.jsonl"
        data_files.append(t_path)
        rows = load_split_jsonl(t_path)
        for r in rows:
            r.setdefault("locale", loc)
        train_records.extend(rows)
    if max_train_examples is not None:
        train_records = train_records[:max_train_examples]

    dev_by_locale: dict[str, list[dict[str, Any]]] = {}
    test_by_locale: dict[str, list[dict[str, Any]]] = {}
    for loc in eval_locales:
        d_path = splits_dir / loc / "dev.jsonl"
        te_path = splits_dir / loc / "test.jsonl"
        data_files.extend([d_path, te_path])
        d_rows = load_split_jsonl(d_path)
        te_rows = load_split_jsonl(te_path)
        if max_eval_examples is not None:
            d_rows = d_rows[:max_eval_examples]
            te_rows = te_rows[:max_eval_examples]
        dev_by_locale[loc] = d_rows
        test_by_locale[loc] = te_rows

    per_seed_dev: dict[str, list[dict[str, float]]] = {loc: [] for loc in eval_locales}
    per_seed_test: dict[str, list[dict[str, float]]] = {loc: [] for loc in eval_locales}
    per_seed_unseen: dict[str, list[dict[str, float]]] = {loc: [] for loc in eval_locales}
    per_seed_timing: dict[str, list[dict[str, float]]] = {loc: [] for loc in eval_locales}
    train_stats: list[dict[str, float]] = []
    first_seed_preds: dict[str, list[dict[str, Any]]] = {}
    meta_info: dict[str, Any] = {}

    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, seed in enumerate(seeds):
        adapter_dir = (out_dir / f"adapter_seed{seed}") if (eval_test and idx == 0) else None
        res = _train_single_lora_seed(
            model_id=model_id,
            train_records=train_records,
            dev_by_locale=dev_by_locale,
            test_by_locale=test_by_locale if eval_test else None,
            lora_r=lora_r,
            lora_alpha=resolved_alpha,
            lora_dropout=lora_dropout,
            load_in_4bit=load_in_4bit,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            grad_accum=grad_accum,
            max_length=max_length,
            eval_batch_size=eval_batch_size,
            max_new_tokens=max_new_tokens,
            seed=seed,
            local_models_dir=local_models_dir,
            local_files_only=local_files_only,
            hf_token=hf_token,
            save_adapter_dir=adapter_dir,
        )
        if idx == 0:
            meta_info = {
                "resolved_source": res["resolved_source"],
                "target_modules": res["target_modules"],
                "total_params": res["total_params"],
                "trainable_params": res["trainable_params"],
                "trainable_pct": res["trainable_pct"],
            }
        train_stats.append(
            {
                "best_epoch": float(res["best_epoch"]),
                "train_sec": float(res["train_sec"]),
                "train_peak_vram_gib": float(res["train_peak_vram_gib"]),
            }
        )

        for loc in eval_locales:
            d_sc = res["dev_by_locale"][loc]
            per_seed_dev[loc].append(
                {
                    "exact_match": float(d_sc["exact_match"]),
                    "intent_accuracy": float(d_sc["intent_accuracy"]),
                    "slot_micro_f1": float(d_sc["slot_micro_f1"]),
                    "json_validity_rate": float(d_sc["json_validity_rate"]),
                }
            )
            if eval_test:
                t_res = res["test_by_locale"][loc]
                t_sc = t_res["scores"]
                per_seed_timing[loc].append(t_res["timing"])
                per_seed_test[loc].append(
                    {
                        "json_validity_rate": float(t_sc["json_validity_rate"]),
                        "intent_accuracy": float(t_sc["intent_accuracy"]),
                        "slot_precision": float(t_sc["slot_precision"]),
                        "slot_recall": float(t_sc["slot_recall"]),
                        "slot_micro_f1": float(t_sc["slot_micro_f1"]),
                        "exact_match": float(t_sc["exact_match"]),
                        "strict_ordered_exact_match": float(
                            t_sc["strict_ordered_exact_match"]
                        ),
                    }
                )
                unseen = t_sc["dedup_unseen"]
                per_seed_unseen[loc].append(
                    {
                        "intent_accuracy": float(unseen["intent_accuracy"]),
                        "slot_micro_f1": float(unseen["slot_micro_f1"]),
                        "exact_match": float(unseen["exact_match"]),
                    }
                )
                if idx == 0:
                    first_seed_preds[loc] = [
                        {
                            "id": gold["id"],
                            "utt": gold["utt"],
                            "gold": json.loads(gold["target_json"]),
                            "pred_line": pred_line,
                            "raw_gen": raw_gen,
                        }
                        for gold, pred_line, raw_gen in zip(
                            test_by_locale[loc],
                            t_res["pred_lines"],
                            t_res["raw_gens"],
                            strict=True,
                        )
                    ]

    dev_summary = {
        "method": f"{'qlora_4bit' if load_in_4bit else 'lora_bf16'}_r{lora_r}",
        "model_id": model_id,
        "train_locales": list(train_locales),
        "train_split": train_split,
        "lora_r": lora_r,
        "lora_alpha": resolved_alpha,
        "load_in_4bit": load_in_4bit,
        "epochs": epochs,
        "lr": lr,
        "seeds": list(seeds),
        "n_train": len(train_records),
        "train_stats": aggregate_seed_metrics(train_stats),
        "dev_by_locale": {loc: aggregate_seed_metrics(per_seed_dev[loc]) for loc in eval_locales},
        **meta_info,
    }
    (out_dir / "dev_summary.json").write_text(
        json.dumps(dev_summary, indent=2) + "\n", encoding="utf-8"
    )

    data_hashes = {str(p.relative_to(splits_dir)): sha256_file(p) for p in sorted(set(data_files))}
    agg_data_hash = combined_sha256(data_hashes)

    if eval_test:
        for loc in eval_locales:
            loc_out = out_dir / loc
            loc_out.mkdir(parents=True, exist_ok=True)
            test_summary = {
                "method": f"{'qlora_4bit' if load_in_4bit else 'lora_bf16'}_r{lora_r}",
                "model_id": model_id,
                "locale": loc,
                "train_locales": list(train_locales),
                "train_split": train_split,
                "lora_r": lora_r,
                "lora_alpha": resolved_alpha,
                "load_in_4bit": load_in_4bit,
                "epochs": epochs,
                "lr": lr,
                "seeds": list(seeds),
                "n_train": len(train_records),
                "n_test": len(test_by_locale[loc]),
                "n_test_dedup_unseen": sum(
                    1 for r in test_by_locale[loc] if not r.get("in_train_exact", False)
                ),
                "train_stats": aggregate_seed_metrics(train_stats),
                "dev_best": aggregate_seed_metrics(per_seed_dev[loc]),
                "test_full": aggregate_seed_metrics(per_seed_test[loc]),
                "test_dedup_unseen": aggregate_seed_metrics(per_seed_unseen[loc]),
                "timing_gpu": aggregate_seed_metrics(per_seed_timing[loc]),
                **meta_info,
            }
            (loc_out / "test_summary.json").write_text(
                json.dumps(test_summary, indent=2) + "\n", encoding="utf-8"
            )
            preds_path = loc_out / f"test_predictions_seed{seeds[0]}.jsonl"
            with preds_path.open("w", encoding="utf-8") as f:
                for row in first_seed_preds[loc]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            write_manifest(
                loc_out / "manifest.json",
                run_name=f"sft_{'qlora' if load_in_4bit else 'lora'}_r{lora_r}_{loc}",
                phase="P3",
                model_id=model_id,
                config={
                    "eval_locale": loc,
                    "train_locales": list(train_locales),
                    "train_split": train_split,
                    "lora_r": lora_r,
                    "lora_alpha": resolved_alpha,
                    "lora_dropout": lora_dropout,
                    "load_in_4bit": load_in_4bit,
                    "epochs": epochs,
                    "lr": lr,
                    "batch_size": batch_size,
                    "grad_accum": grad_accum,
                    "seeds": list(seeds),
                },
                seed=int(np.mean(seeds)),
                data_files=sorted(set(data_files)),
                data_base_dir=splits_dir,
                data_hash=agg_data_hash,
            )

    write_manifest(
        out_dir / "manifest.json",
        run_name=f"sft_{'qlora' if load_in_4bit else 'lora'}_r{lora_r}",
        phase="P3",
        model_id=model_id,
        config={
            "train_locales": list(train_locales),
            "eval_locales": list(eval_locales),
            "train_split": train_split,
            "lora_r": lora_r,
            "lora_alpha": resolved_alpha,
            "load_in_4bit": load_in_4bit,
            "epochs": epochs,
            "lr": lr,
            "seeds": list(seeds),
            "eval_test": eval_test,
        },
        seed=int(np.mean(seeds)),
        data_files=sorted(set(data_files)),
        data_base_dir=splits_dir,
        data_hash=agg_data_hash,
    )
    return dev_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 LoRA/QLoRA SFT training.")
    parser.add_argument("--model-id", type=str, default="meta-llama/Llama-3.2-3B")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/massive-1.1"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-locales", nargs="+", default=["hi-IN"])
    parser.add_argument("--eval-locales", nargs="+", default=["hi-IN"])
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SWEEP_SEEDS))
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--local-models-dir", type=Path, default=Path("models"))
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)

    summary = run_lora_sft(
        model_id=args.model_id,
        splits_dir=args.splits_dir,
        out_dir=args.out_dir,
        train_locales=tuple(args.train_locales),
        eval_locales=tuple(args.eval_locales),
        train_split=args.train_split,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        load_in_4bit=args.load_in_4bit,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        eval_batch_size=args.eval_batch_size,
        max_new_tokens=args.max_new_tokens,
        seeds=tuple(args.seeds),
        eval_test=args.eval_test,
        local_models_dir=args.local_models_dir,
        local_files_only=args.local_files_only,
    )
    for loc, dev_metrics in summary["dev_by_locale"].items():
        em = dev_metrics["exact_match"]
        print(
            f"[{summary['method']} train={args.train_locales} eval={loc}] "
            f"dev EM={em['mean']*100:.2f}±{em['std']*100:.2f}% "
            f"trainable={summary['trainable_pct']}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
