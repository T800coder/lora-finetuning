"""Phase 2C multilingual encoder baseline (XLM-R / MuRIL) with joint intent + BIO slot heads."""

from __future__ import annotations

import argparse
import copy
import functools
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
import torch.nn as nn
import torch.nn.functional as F
from dotenv import load_dotenv
from torch.utils.data import DataLoader, Dataset

from lora_ft.baselines.classical import align_slots_to_bio, decode_bio_to_slots
from lora_ft.data.splits import load_split_jsonl
from lora_ft.eval.metrics import aggregate_seed_metrics, score_predictions
from lora_ft.manifest import combined_sha256, sha256_file, write_manifest
from lora_ft.phase0.probe import _resolve_model_source

DEFAULT_LRS: tuple[float, ...] = (2e-5, 3e-5, 5e-5)
DEFAULT_SWEEP_SEEDS: tuple[int, ...] = (42, 43, 44)
DEFAULT_FINAL_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)


def build_label_maps(
    train_records: Sequence[dict[str, Any]],
) -> tuple[dict[str, int], list[str], dict[str, int], list[str]]:
    """Build deterministic intent and BIO slot tag mappings from training records."""
    intents = sorted({str(r["intent"]) for r in train_records})
    intent2id = {label: idx for idx, label in enumerate(intents)}

    slot_types: set[str] = set()
    for rec in train_records:
        for slot_type, _ in rec["slots"]:
            slot_types.add(str(slot_type).strip())

    bio_tags = ["O"]
    for st in sorted(slot_types):
        bio_tags.append(f"B-{st}")
        bio_tags.append(f"I-{st}")
    bio2id = {tag: idx for idx, tag in enumerate(bio_tags)}
    return intent2id, intents, bio2id, bio_tags


class WordBIODataset(Dataset[dict[str, Any]]):
    """Dataset yielding whitespace words, BIO tags, and intent label IDs."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        *,
        intent2id: dict[str, int],
        bio2id: dict[str, int],
    ) -> None:
        self.items: list[dict[str, Any]] = []
        for rec in records:
            words, tags = align_slots_to_bio(str(rec["utt"]), rec["slots"])
            if not words:
                words = [str(rec["utt"]) or "."]
                tags = ["O"]
            tag_ids = [bio2id.get(t, 0) for t in tags]
            intent_id = intent2id[str(rec["intent"])]
            self.items.append(
                {
                    "words": words,
                    "tag_ids": tag_ids,
                    "intent_id": intent_id,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def encode_word_bio_batch(
    batch: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int = 128,
) -> dict[str, Any]:
    """Tokenize word-split examples and align BIO labels onto first subword tokens."""
    words_batch = [item["words"] for item in batch]
    enc = tokenizer(
        words_batch,
        is_split_into_words=True,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    seq_len = int(enc["input_ids"].shape[1])
    slot_labels = torch.full((len(batch), seq_len), -100, dtype=torch.long)
    word_positions: list[list[tuple[int, int]]] = []

    for b_idx, item in enumerate(batch):
        w_ids = enc.word_ids(batch_index=b_idx)
        prev_word: int | None = None
        positions: list[tuple[int, int]] = []
        for tok_idx, word_idx in enumerate(w_ids):
            if word_idx is None:
                continue
            if word_idx != prev_word:
                if word_idx < len(item["tag_ids"]):
                    slot_labels[b_idx, tok_idx] = int(item["tag_ids"][word_idx])
                    positions.append((word_idx, tok_idx))
            prev_word = word_idx
        word_positions.append(positions)

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "intent_labels": torch.tensor([int(item["intent_id"]) for item in batch], dtype=torch.long),
        "slot_labels": slot_labels,
        "words_batch": words_batch,
        "word_positions": word_positions,
    }


class JointIntentSlotEncoder(nn.Module):
    """Encoder backbone with joint [CLS] intent head and token-level BIO slot head."""

    def __init__(
        self,
        backbone: Any,
        *,
        num_intents: int,
        num_bio_tags: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        hidden_size = int(backbone.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden_size, num_intents)
        self.slot_head = nn.Linear(hidden_size, num_bio_tags)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        intent_labels: torch.Tensor | None = None,
        slot_labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = self.dropout(out.last_hidden_state)
        cls_out = seq_out[:, 0, :]
        intent_logits = self.intent_head(cls_out)
        slot_logits = self.slot_head(seq_out)

        loss: torch.Tensor | None = None
        if intent_labels is not None and slot_labels is not None:
            loss_intent = F.cross_entropy(intent_logits, intent_labels)
            loss_slot = F.cross_entropy(
                slot_logits.view(-1, slot_logits.shape[-1]),
                slot_labels.view(-1),
                ignore_index=-100,
            )
            loss = loss_intent + loss_slot

        return {
            "loss": loss,
            "intent_logits": intent_logits,
            "slot_logits": slot_logits,
        }


def predict_encoder_json(
    model: JointIntentSlotEncoder,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    *,
    intent2id: dict[str, int],
    id2intent: Sequence[str],
    bio2id: dict[str, int],
    id2bio: Sequence[str],
    batch_size: int = 64,
    max_length: int = 128,
    warmup_records: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Run batched encoder inference and return JSON predictions + latency/VRAM stats."""
    model.eval()
    device = next(model.parameters()).device
    is_cuda = device.type == "cuda"

    def _run_slice(sub_records: Sequence[dict[str, Any]]) -> list[str]:
        ds = WordBIODataset(sub_records, intent2id=intent2id, bio2id=bio2id)
        collate_fn = functools.partial(
            encode_word_bio_batch, tokenizer=tokenizer, max_length=max_length
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )
        preds: list[str] = []
        with torch.inference_mode():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                if is_cuda:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                intent_ids = out["intent_logits"].argmax(dim=-1).cpu().tolist()
                slot_ids_batch = out["slot_logits"].argmax(dim=-1).cpu().tolist()

                for b_idx, (words, positions) in enumerate(
                    zip(batch["words_batch"], batch["word_positions"], strict=True)
                ):
                    word_tags = ["O"] * len(words)
                    for word_idx, tok_idx in positions:
                        word_tags[word_idx] = id2bio[int(slot_ids_batch[b_idx][tok_idx])]
                    slots = decode_bio_to_slots(words, word_tags)
                    intent = id2intent[int(intent_ids[b_idx])]
                    preds.append(json.dumps({"intent": intent, "slots": slots}, ensure_ascii=False))
        return preds

    if warmup_records:
        _ = _run_slice(warmup_records[: min(batch_size, len(warmup_records))])

    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    raw_preds = _run_slice(records)
    if is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    n = max(1, len(records))
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if is_cuda else 0.0
    timing = {
        "inference_sec": round(elapsed, 4),
        "ms_per_1k_examples": round((elapsed / n) * 1000.0 * 1000.0, 2),
        "examples_per_sec": round(n / max(1e-9, elapsed), 2),
        "peak_vram_allocated_gib": peak_gib,
    }
    return raw_preds, timing


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_encoder_backbone_and_tokenizer(
    model_id: str,
    *,
    local_models_dir: Path | None,
    local_files_only: bool,
    hf_token: str | None,
) -> tuple[Any, Any, str]:
    from transformers import AutoModel, AutoTokenizer

    resolved = _resolve_model_source(model_id, local_models_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        resolved,
        local_files_only=local_files_only,
        token=hf_token,
        use_fast=True,
    )
    backbone = AutoModel.from_pretrained(
        resolved,
        local_files_only=local_files_only,
        token=hf_token,
    )
    return backbone, tokenizer, resolved


def _train_single_encoder_seed(
    *,
    model_id: str,
    train_records: Sequence[dict[str, Any]],
    dev_records: Sequence[dict[str, Any]],
    intent2id: dict[str, int],
    id2intent: Sequence[str],
    bio2id: dict[str, int],
    id2bio: Sequence[str],
    lr: float,
    epochs: int,
    batch_size: int,
    max_length: int,
    seed: int,
    local_models_dir: Path | None,
    local_files_only: bool,
    hf_token: str | None,
    test_records: Sequence[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[str] | None, dict[str, float] | None, str]:
    from transformers import get_cosine_schedule_with_warmup

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"

    backbone, tokenizer, resolved = _load_encoder_backbone_and_tokenizer(
        model_id,
        local_models_dir=local_models_dir,
        local_files_only=local_files_only,
        hf_token=hf_token,
    )
    model = JointIntentSlotEncoder(
        backbone,
        num_intents=len(id2intent),
        num_bio_tags=len(id2bio),
    ).to(device)

    train_ds = WordBIODataset(train_records, intent2id=intent2id, bio2id=bio2id)
    train_collate = functools.partial(
        encode_word_bio_batch, tokenizer=tokenizer, max_length=max_length
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=train_collate,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    best_dev_em = -1.0
    best_dev_scores: dict[str, Any] = {}
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    t_train0 = time.perf_counter()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            intent_labels = batch["intent_labels"].to(device)
            slot_labels = batch["slot_labels"].to(device)

            if is_cuda:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        intent_labels=intent_labels,
                        slot_labels=slot_labels,
                    )
            else:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    intent_labels=intent_labels,
                    slot_labels=slot_labels,
                )
            loss = out["loss"]
            assert loss is not None
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        dev_preds, _ = predict_encoder_json(
            model,
            tokenizer,
            dev_records,
            intent2id=intent2id,
            id2intent=id2intent,
            bio2id=bio2id,
            id2bio=id2bio,
            batch_size=max(32, batch_size),
            max_length=max_length,
        )
        dev_scores = score_predictions(dev_records, dev_preds)
        if float(dev_scores["exact_match"]) > best_dev_em:
            best_dev_em = float(dev_scores["exact_match"])
            best_dev_scores = dev_scores
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    train_sec = round(time.perf_counter() - t_train0, 3)
    train_peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if is_cuda else 0.0

    dev_result = {
        "best_epoch": best_epoch,
        "train_sec": train_sec,
        "train_peak_vram_gib": train_peak_gib,
        **{
            k: best_dev_scores[k]
            for k in (
                "exact_match",
                "intent_accuracy",
                "slot_micro_f1",
                "json_validity_rate",
            )
        },
    }

    test_scores: dict[str, Any] | None = None
    test_preds: list[str] | None = None
    test_timing: dict[str, float] | None = None
    if test_records is not None and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        test_preds, test_timing = predict_encoder_json(
            model,
            tokenizer,
            test_records,
            intent2id=intent2id,
            id2intent=id2intent,
            bio2id=bio2id,
            id2bio=id2bio,
            batch_size=max(64, batch_size),
            max_length=max_length,
            warmup_records=dev_records,
        )
        test_scores = score_predictions(test_records, test_preds)

    del model, backbone, tokenizer, optimizer, scheduler, best_state
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    return dev_result, test_scores, test_preds, test_timing, resolved


def run_encoder_experiment(
    *,
    model_id: str,
    locale_dir: Path,
    out_dir: Path,
    locale: str,
    train_file: str = "train.jsonl",
    lrs: tuple[float, ...] = DEFAULT_LRS,
    fixed_lr: float | None = None,
    epochs: int = 8,
    batch_size: int = 32,
    max_length: int = 128,
    sweep_seeds: tuple[int, ...] = DEFAULT_SWEEP_SEEDS,
    final_seeds: tuple[int, ...] = DEFAULT_FINAL_SEEDS,
    eval_test: bool = True,
    local_models_dir: Path | None = Path("models"),
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Tune LR on ``dev`` only (R3), then optionally run 5-seed ``test`` evaluation (R4, R5)."""
    load_dotenv()
    hf_token = os.environ.get("HF_TOKEN") or None
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        local_files_only = True
    if local_files_only:
        os.environ.setdefault("USE_HUB_KERNELS", "0")

    train_path = locale_dir / train_file
    dev_path = locale_dir / "dev.jsonl"
    test_path = locale_dir / "test.jsonl"

    train_records = load_split_jsonl(train_path)
    dev_records = load_split_jsonl(dev_path)
    test_records = load_split_jsonl(test_path)

    intent2id, id2intent, bio2id, id2bio = build_label_maps(train_records)

    out_dir.mkdir(parents=True, exist_ok=True)
    sweep_rows: list[dict[str, Any]] = []
    resolved_source = model_id

    if fixed_lr is None:
        for lr in lrs:
            per_seed_dev: list[dict[str, float]] = []
            for seed in sweep_seeds:
                dev_res, _, _, _, resolved_source = _train_single_encoder_seed(
                    model_id=model_id,
                    train_records=train_records,
                    dev_records=dev_records,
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
                    test_records=None,
                )
                per_seed_dev.append(
                    {
                        "exact_match": float(dev_res["exact_match"]),
                        "intent_accuracy": float(dev_res["intent_accuracy"]),
                        "slot_micro_f1": float(dev_res["slot_micro_f1"]),
                        "best_epoch": float(dev_res["best_epoch"]),
                    }
                )
            sweep_rows.append(
                {"lr": lr, "dev": aggregate_seed_metrics(per_seed_dev), "per_seed": per_seed_dev}
            )
        best_entry = max(sweep_rows, key=lambda r: r["dev"]["exact_match"]["mean"])
        best_lr = float(best_entry["lr"])
        (out_dir / "dev_sweep.json").write_text(
            json.dumps({"locale": locale, "best_lr": best_lr, "sweep": sweep_rows}, indent=2)
            + "\n",
            encoding="utf-8",
        )
    else:
        best_lr = float(fixed_lr)

    summary: dict[str, Any] = {
        "method": "multilingual_encoder",
        "model_id": model_id,
        "resolved_source": resolved_source,
        "locale": locale,
        "train_file": train_file,
        "best_lr": best_lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "n_train": len(train_records),
        "n_dev": len(dev_records),
        "n_test": len(test_records),
        "n_test_dedup_unseen": sum(1 for r in test_records if not r.get("in_train_exact", False)),
    }

    if eval_test:
        dev_final_metrics: list[dict[str, float]] = []
        full_seed_metrics: list[dict[str, float]] = []
        unseen_seed_metrics: list[dict[str, float]] = []
        timings: list[dict[str, float]] = []
        first_preds: list[str] = []

        for idx, seed in enumerate(final_seeds):
            dev_res, test_scores, test_preds, test_timing, resolved_source = (
                _train_single_encoder_seed(
                    model_id=model_id,
                    train_records=train_records,
                    dev_records=dev_records,
                    intent2id=intent2id,
                    id2intent=id2intent,
                    bio2id=bio2id,
                    id2bio=id2bio,
                    lr=best_lr,
                    epochs=epochs,
                    batch_size=batch_size,
                    max_length=max_length,
                    seed=seed,
                    local_models_dir=local_models_dir,
                    local_files_only=local_files_only,
                    hf_token=hf_token,
                    test_records=test_records,
                )
            )
            assert test_scores is not None and test_preds is not None and test_timing is not None
            dev_final_metrics.append(
                {
                    "exact_match": float(dev_res["exact_match"]),
                    "train_sec": float(dev_res["train_sec"]),
                    "train_peak_vram_gib": float(dev_res["train_peak_vram_gib"]),
                }
            )
            timings.append(test_timing)
            if idx == 0:
                first_preds = test_preds
            full_seed_metrics.append(
                {
                    "json_validity_rate": float(test_scores["json_validity_rate"]),
                    "intent_accuracy": float(test_scores["intent_accuracy"]),
                    "slot_precision": float(test_scores["slot_precision"]),
                    "slot_recall": float(test_scores["slot_recall"]),
                    "slot_micro_f1": float(test_scores["slot_micro_f1"]),
                    "exact_match": float(test_scores["exact_match"]),
                    "strict_ordered_exact_match": float(
                        test_scores["strict_ordered_exact_match"]
                    ),
                }
            )
            unseen = test_scores["dedup_unseen"]
            unseen_seed_metrics.append(
                {
                    "intent_accuracy": float(unseen["intent_accuracy"]),
                    "slot_micro_f1": float(unseen["slot_micro_f1"]),
                    "exact_match": float(unseen["exact_match"]),
                }
            )

        summary["resolved_source"] = resolved_source
        summary["final_seeds"] = list(final_seeds)
        summary["dev_final"] = aggregate_seed_metrics(dev_final_metrics)
        summary["test_full"] = aggregate_seed_metrics(full_seed_metrics)
        summary["test_dedup_unseen"] = aggregate_seed_metrics(unseen_seed_metrics)
        summary["timing_gpu"] = aggregate_seed_metrics(timings)

        (out_dir / "test_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        preds_path = out_dir / f"test_predictions_seed{final_seeds[0]}.jsonl"
        with preds_path.open("w", encoding="utf-8") as f:
            for gold, pred_json in zip(test_records, first_preds, strict=True):
                f.write(
                    json.dumps(
                        {
                            "id": gold["id"],
                            "utt": gold["utt"],
                            "gold": json.loads(gold["target_json"]),
                            "pred": json.loads(pred_json),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    data_files = [train_path, dev_path, test_path]
    data_hashes = {p.name: sha256_file(p) for p in data_files}
    write_manifest(
        out_dir / "manifest.json",
        run_name=f"encoder_{model_id.rsplit('/', maxsplit=1)[-1]}_{locale}",
        phase="P2C",
        model_id=model_id,
        config={
            "locale": locale,
            "train_file": train_file,
            "best_lr": best_lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "max_length": max_length,
            "sweep_seeds": list(sweep_seeds),
            "final_seeds": list(final_seeds) if eval_test else [],
        },
        seed=int(np.mean(final_seeds)) if eval_test else int(np.mean(sweep_seeds)),
        data_files=data_files,
        data_base_dir=locale_dir,
        data_hash=combined_sha256(data_hashes),
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2C multilingual encoder baseline.")
    parser.add_argument("--model-id", type=str, default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/massive-1.1"))
    parser.add_argument("--locales", nargs="+", default=["hi-IN", "en-US"])
    parser.add_argument("--train-file", type=str, default="train.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lrs", nargs="+", type=float, default=list(DEFAULT_LRS))
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--sweep-seeds", nargs="+", type=int, default=list(DEFAULT_SWEEP_SEEDS))
    parser.add_argument("--final-seeds", nargs="+", type=int, default=list(DEFAULT_FINAL_SEEDS))
    parser.add_argument("--no-eval-test", action="store_true")
    parser.add_argument("--local-models-dir", type=Path, default=Path("models"))
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)

    for locale in args.locales:
        summary = run_encoder_experiment(
            model_id=args.model_id,
            locale_dir=args.splits_dir / locale,
            out_dir=args.out_dir / locale,
            locale=locale,
            train_file=args.train_file,
            lrs=tuple(args.lrs),
            fixed_lr=args.lr,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_length=args.max_length,
            sweep_seeds=tuple(args.sweep_seeds),
            final_seeds=tuple(args.final_seeds),
            eval_test=not args.no_eval_test,
            local_models_dir=args.local_models_dir,
            local_files_only=args.local_files_only,
        )
        if "test_full" in summary:
            em = summary["test_full"]["exact_match"]
            ia = summary["test_full"]["intent_accuracy"]
            f1 = summary["test_full"]["slot_micro_f1"]
            ms1k = summary["timing_gpu"]["ms_per_1k_examples"]
            print(
                f"[{args.model_id} {locale} {args.train_file}] lr={summary['best_lr']} | "
                f"EM={em['mean']*100:.2f}±{em['std']*100:.2f}% | "
                f"Intent={ia['mean']*100:.2f}% | SlotF1={f1['mean']*100:.2f}% | "
                f"GPU={ms1k['mean']:.1f} ms/1k"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
