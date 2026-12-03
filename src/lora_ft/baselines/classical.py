"""Phase 2A classical baseline: TF-IDF + linear intent & BIO slot tagger (Requirement R1)."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import FeatureUnion

from lora_ft.data.splits import load_split_jsonl
from lora_ft.eval.metrics import aggregate_seed_metrics, score_predictions
from lora_ft.manifest import combined_sha256, sha256_file, write_manifest

DEFAULT_ALPHAS: tuple[float, ...] = (1e-5, 3e-5, 1e-4, 3e-4)
DEFAULT_SWEEP_SEEDS: tuple[int, ...] = (42, 43, 44)
DEFAULT_FINAL_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)

_WS_TOKEN_RE = re.compile(r"\S+")


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    """Split utterance into ``(token, start_char, end_char)`` tuples."""
    return [(m.group(0), m.start(), m.end()) for m in _WS_TOKEN_RE.finditer(text)]


def align_slots_to_bio(
    utt: str,
    slots: Sequence[Sequence[str]],
) -> tuple[list[str], list[str]]:
    """Convert ``(utt, [[slot_type, value], ...])`` into whitespace tokens + BIO tags."""
    span_tokens = tokenize_with_spans(utt)
    tokens = [tok for tok, _, _ in span_tokens]
    tags = ["O"] * len(tokens)

    cursor = 0
    for slot_item in slots:
        slot_type = str(slot_item[0]).strip()
        slot_val = str(slot_item[1]).strip()
        if not slot_type or not slot_val:
            continue

        idx = utt.find(slot_val, cursor)
        if idx == -1:
            idx = utt.find(slot_val)
        if idx == -1:
            continue

        span_end = idx + len(slot_val)
        overlap = [
            i
            for i, (_, tok_start, tok_end) in enumerate(span_tokens)
            if tok_end > idx and tok_start < span_end and tags[i] == "O"
        ]
        if overlap:
            tags[overlap[0]] = f"B-{slot_type}"
            for i in overlap[1:]:
                tags[i] = f"I-{slot_type}"
            cursor = span_end

    return tokens, tags


def decode_bio_to_slots(tokens: Sequence[str], tags: Sequence[str]) -> list[list[str]]:
    """Decode predicted BIO tags over whitespace tokens back into ``[[slot, value], ...]``."""
    slots: list[list[str]] = []
    cur_type: str | None = None
    cur_tokens: list[str] = []

    def _flush() -> None:
        nonlocal cur_type, cur_tokens
        if cur_type is not None and cur_tokens:
            slots.append([cur_type, " ".join(cur_tokens)])
        cur_type = None
        cur_tokens = []

    for tok, tag in zip(tokens, tags, strict=True):
        if tag.startswith("B-"):
            _flush()
            cur_type = tag[2:]
            cur_tokens = [tok]
        elif tag.startswith("I-"):
            slot_type = tag[2:]
            if cur_type == slot_type:
                cur_tokens.append(tok)
            else:
                _flush()
                cur_type = slot_type
                cur_tokens = [tok]
        else:
            _flush()

    _flush()
    return slots


def _token_features(tokens: Sequence[str], idx: int) -> dict[str, Any]:
    word = tokens[idx]
    lower = word.lower()
    prev_word = tokens[idx - 1].lower() if idx > 0 else "<BOS>"
    next_word = tokens[idx + 1].lower() if idx + 1 < len(tokens) else "<EOS>"
    return {
        "bias": 1.0,
        "word": word,
        "lower": lower,
        "len": len(word),
        "is_digit": word.isdigit(),
        "is_title": word.istitle(),
        "prefix2": lower[:2],
        "prefix3": lower[:3],
        "suffix2": lower[-2:],
        "suffix3": lower[-3:],
        "prev_word": prev_word,
        "next_word": next_word,
        "is_first": idx == 0,
        "is_last": idx == len(tokens) - 1,
    }


def _extract_slot_dataset(
    records: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[tuple[int, list[str]]]]:
    feat_rows: list[dict[str, Any]] = []
    tag_rows: list[str] = []
    utt_slices: list[tuple[int, list[str]]] = []

    for rec in records:
        tokens, tags = align_slots_to_bio(str(rec["utt"]), rec["slots"])
        start = len(feat_rows)
        for idx in range(len(tokens)):
            feat_rows.append(_token_features(tokens, idx))
            tag_rows.append(tags[idx])
        utt_slices.append((start, tokens))

    return feat_rows, tag_rows, utt_slices


def _as_int32_csr(mat: Any) -> Any:
    """Ensure sparse CSR matrix uses 32-bit index arrays required by SGDClassifier."""
    csr = mat.tocsr()
    if csr.indices.dtype != np.int32:
        csr.indices = csr.indices.astype(np.int32, copy=False)
    if csr.indptr.dtype != np.int32:
        csr.indptr = csr.indptr.astype(np.int32, copy=False)
    return csr


class ClassicalIntentSlotModel:
    """Joint TF-IDF + linear intent classifier and lexical-context BIO slot tagger."""

    def __init__(self, *, alpha: float = 1e-4, seed: int = 42, max_iter: int = 100) -> None:
        self.alpha = alpha
        self.seed = seed
        self.max_iter = max_iter

        self.intent_vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
                (
                    "char_wb",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
            ]
        )
        self.intent_clf = SGDClassifier(
            loss="log_loss",
            alpha=alpha,
            max_iter=max_iter,
            tol=1e-3,
            random_state=seed,
            n_jobs=-1,
        )
        self.slot_vectorizer = DictVectorizer()
        self.slot_clf = SGDClassifier(
            loss="log_loss",
            alpha=alpha,
            max_iter=max_iter,
            tol=1e-3,
            random_state=seed,
            n_jobs=-1,
        )
        self._single_slot_tag: str | None = None

    def fit(self, train_records: Sequence[dict[str, Any]]) -> ClassicalIntentSlotModel:
        utts = [str(r["utt"]) for r in train_records]
        intents = [str(r["intent"]) for r in train_records]
        x_intent = _as_int32_csr(self.intent_vectorizer.fit_transform(utts))
        self.intent_clf.fit(x_intent, intents)

        slot_feats, slot_tags, _ = _extract_slot_dataset(train_records)
        x_slot = _as_int32_csr(self.slot_vectorizer.fit_transform(slot_feats))
        unique_tags = set(slot_tags)
        if len(unique_tags) == 1:
            self._single_slot_tag = next(iter(unique_tags))
        else:
            self._single_slot_tag = None
            self.slot_clf.fit(x_slot, slot_tags)
        return self

    def predict_json(self, records: Sequence[dict[str, Any]]) -> list[str]:
        if not records:
            return []

        utts = [str(r["utt"]) for r in records]
        x_intent = _as_int32_csr(self.intent_vectorizer.transform(utts))
        pred_intents = self.intent_clf.predict(x_intent)

        feat_rows: list[dict[str, Any]] = []
        utt_spans: list[tuple[int, list[str]]] = []
        for utt in utts:
            tokens = [tok for tok, _, _ in tokenize_with_spans(utt)]
            start = len(feat_rows)
            for idx in range(len(tokens)):
                feat_rows.append(_token_features(tokens, idx))
            utt_spans.append((start, tokens))

        if not feat_rows:
            pred_tags: list[str] = []
        elif self._single_slot_tag is not None:
            pred_tags = [self._single_slot_tag] * len(feat_rows)
        else:
            x_slot = _as_int32_csr(self.slot_vectorizer.transform(feat_rows))
            pred_tags = [str(t) for t in self.slot_clf.predict(x_slot)]

        outputs: list[str] = []
        for intent, (start, tokens) in zip(pred_intents, utt_spans, strict=True):
            tags = pred_tags[start : start + len(tokens)]
            slots = decode_bio_to_slots(tokens, tags)
            outputs.append(
                json.dumps({"intent": str(intent), "slots": slots}, ensure_ascii=False)
            )
        return outputs


def _evaluate_once(
    train_records: Sequence[dict[str, Any]],
    eval_records: Sequence[dict[str, Any]],
    *,
    alpha: float,
    seed: int,
    warmup_records: Sequence[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[str], dict[str, float]]:
    t_fit0 = time.perf_counter()
    model = ClassicalIntentSlotModel(alpha=alpha, seed=seed).fit(train_records)
    train_sec = time.perf_counter() - t_fit0

    if warmup_records:
        _ = model.predict_json(warmup_records[:64])

    t_inf0 = time.perf_counter()
    raw_preds = model.predict_json(eval_records)
    inf_sec = time.perf_counter() - t_inf0

    n_eval = max(1, len(eval_records))
    timing = {
        "train_sec": round(train_sec, 4),
        "inference_sec": round(inf_sec, 4),
        "ms_per_1k_examples": round((inf_sec / n_eval) * 1000.0 * 1000.0, 3),
        "examples_per_sec": round(n_eval / max(1e-9, inf_sec), 2),
    }
    scores = score_predictions(eval_records, raw_preds)
    return scores, raw_preds, timing


def run_classical_locale(
    *,
    locale_dir: Path,
    out_dir: Path,
    locale: str,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    sweep_seeds: tuple[int, ...] = DEFAULT_SWEEP_SEEDS,
    final_seeds: tuple[int, ...] = DEFAULT_FINAL_SEEDS,
) -> dict[str, Any]:
    """Tune alpha on ``dev`` only (R3), then evaluate ``test`` once over 5 seeds (R4, R5)."""
    train_path = locale_dir / "train.jsonl"
    dev_path = locale_dir / "dev.jsonl"
    test_path = locale_dir / "test.jsonl"

    train_records = load_split_jsonl(train_path)
    dev_records = load_split_jsonl(dev_path)
    test_records = load_split_jsonl(test_path)

    sweep_rows: list[dict[str, Any]] = []
    for alpha in alphas:
        per_seed_dev: list[dict[str, float]] = []
        for seed in sweep_seeds:
            scores, _, _ = _evaluate_once(
                train_records,
                dev_records,
                alpha=alpha,
                seed=seed,
            )
            per_seed_dev.append(
                {
                    "exact_match": float(scores["exact_match"]),
                    "intent_accuracy": float(scores["intent_accuracy"]),
                    "slot_micro_f1": float(scores["slot_micro_f1"]),
                }
            )
        agg = aggregate_seed_metrics(per_seed_dev)
        sweep_rows.append({"alpha": alpha, "dev": agg, "per_seed": per_seed_dev})

    best_entry = max(sweep_rows, key=lambda r: r["dev"]["exact_match"]["mean"])
    best_alpha = float(best_entry["alpha"])

    # Freeze best_alpha and evaluate on test across final_seeds.
    full_seed_metrics: list[dict[str, float]] = []
    unseen_seed_metrics: list[dict[str, float]] = []
    timings: list[dict[str, float]] = []
    sample_preds: list[str] = []

    for idx, seed in enumerate(final_seeds):
        scores, raw_preds, timing = _evaluate_once(
            train_records,
            test_records,
            alpha=best_alpha,
            seed=seed,
            warmup_records=dev_records,
        )
        timings.append(timing)
        if idx == 0:
            sample_preds = raw_preds
        full_seed_metrics.append(
            {
                "json_validity_rate": float(scores["json_validity_rate"]),
                "intent_accuracy": float(scores["intent_accuracy"]),
                "slot_precision": float(scores["slot_precision"]),
                "slot_recall": float(scores["slot_recall"]),
                "slot_micro_f1": float(scores["slot_micro_f1"]),
                "exact_match": float(scores["exact_match"]),
                "strict_ordered_exact_match": float(scores["strict_ordered_exact_match"]),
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

    out_dir.mkdir(parents=True, exist_ok=True)
    dev_sweep_path = out_dir / "dev_sweep.json"
    dev_sweep_path.write_text(
        json.dumps(
            {"locale": locale, "best_alpha": best_alpha, "sweep": sweep_rows},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    test_summary = {
        "method": "classical_tfidf_sgd",
        "locale": locale,
        "best_alpha": best_alpha,
        "final_seeds": list(final_seeds),
        "n_train": len(train_records),
        "n_dev": len(dev_records),
        "n_test": len(test_records),
        "n_test_dedup_unseen": sum(1 for r in test_records if not r.get("in_train_exact", False)),
        "dev_best": best_entry["dev"],
        "test_full": aggregate_seed_metrics(full_seed_metrics),
        "test_dedup_unseen": aggregate_seed_metrics(unseen_seed_metrics),
        "timing_cpu": aggregate_seed_metrics(timings),
    }
    summary_path = out_dir / "test_summary.json"
    summary_path.write_text(json.dumps(test_summary, indent=2) + "\n", encoding="utf-8")

    preds_path = out_dir / f"test_predictions_seed{final_seeds[0]}.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for gold, pred_json in zip(test_records, sample_preds, strict=True):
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
        run_name=f"classical_{locale}",
        phase="P2A",
        model_id="tfidf_sgd_logreg",
        config={
            "locale": locale,
            "alphas": list(alphas),
            "best_alpha": best_alpha,
            "sweep_seeds": list(sweep_seeds),
            "final_seeds": list(final_seeds),
            "hardware": "cpu",
        },
        seed=int(np.mean(final_seeds)),
        data_files=data_files,
        data_base_dir=locale_dir,
        data_hash=combined_sha256(data_hashes),
    )
    return test_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2A classical baseline.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/massive-1.1"))
    parser.add_argument("--locales", nargs="+", default=["hi-IN", "en-US"])
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase2/classical"))
    args = parser.parse_args(argv)

    for locale in args.locales:
        summary = run_classical_locale(
            locale_dir=args.splits_dir / locale,
            out_dir=args.out_dir / locale,
            locale=locale,
        )
        em = summary["test_full"]["exact_match"]
        ia = summary["test_full"]["intent_accuracy"]
        f1 = summary["test_full"]["slot_micro_f1"]
        ms1k = summary["timing_cpu"]["ms_per_1k_examples"]
        print(
            f"[{locale}] alpha={summary['best_alpha']} | "
            f"EM={em['mean']*100:.2f}±{em['std']*100:.2f}% | "
            f"Intent={ia['mean']*100:.2f}±{ia['std']*100:.2f}% | "
            f"SlotF1={f1['mean']*100:.2f}±{f1['std']*100:.2f}% | "
            f"CPU={ms1k['mean']:.1f} ms/1k"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
