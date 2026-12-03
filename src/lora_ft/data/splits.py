"""Phase 1 frozen dataset splits, SHA-256 manifest, and stratified D4 subsets."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lora_ft.data.massive import MassiveExample, load_massive_locale
from lora_ft.manifest import combined_sha256, sha256_file

DEFAULT_FRACTIONS: tuple[tuple[str, float], ...] = (
    ("train_1pct", 0.01),
    ("train_10pct", 0.10),
)


def example_to_record(ex: MassiveExample, *, in_train_exact: bool) -> dict[str, Any]:
    """Convert a ``MassiveExample`` into a frozen processed JSONL record."""
    return {
        "id": ex.id,
        "locale": ex.locale,
        "partition": ex.partition,
        "scenario": ex.scenario,
        "intent": ex.intent,
        "utt": ex.utt,
        "slots": [[slot, val] for slot, val in ex.slots],
        "target_json": ex.to_target_json(slot_format="pairs"),
        "in_train_exact": in_train_exact,
    }


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    """Write JSONL records atomically with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_split_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load a processed split JSONL file."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def stratified_subset(
    records: Sequence[dict[str, Any]],
    fraction: float,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a deterministic stratified subset by ``intent`` preserving relative order."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if not records:
        return []
    if fraction == 1.0:
        return list(records)

    total = len(records)
    target_n = max(1, round(total * fraction))

    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        buckets[str(rec["intent"])].append(idx)

    rng = random.Random(seed)
    for intent in sorted(buckets.keys()):
        rng.shuffle(buckets[intent])

    num_intents = len(buckets)
    counts: dict[str, int] = {intent: 0 for intent in buckets}

    if target_n >= num_intents:
        for intent in buckets:
            counts[intent] = 1
        remaining = target_n - num_intents
        cap_total = sum(len(buckets[i]) - 1 for i in buckets)
        if remaining > 0 and cap_total > 0:
            raw_alloc = {
                i: remaining * (len(buckets[i]) - 1) / cap_total for i in buckets
            }
            for i, val in raw_alloc.items():
                add = min(len(buckets[i]) - counts[i], int(val))
                counts[i] += add
            leftover = target_n - sum(counts.values())
            if leftover > 0:
                order = sorted(
                    buckets.keys(),
                    key=lambda i: (raw_alloc[i] - int(raw_alloc[i]), i),
                    reverse=True,
                )
                for i in order:
                    if leftover == 0:
                        break
                    if counts[i] < len(buckets[i]):
                        counts[i] += 1
                        leftover -= 1
    else:
        raw_alloc = {i: target_n * len(buckets[i]) / total for i in buckets}
        for i, val in raw_alloc.items():
            counts[i] = min(len(buckets[i]), int(val))
        leftover = target_n - sum(counts.values())
        if leftover > 0:
            order = sorted(
                buckets.keys(),
                key=lambda i: (raw_alloc[i] - int(raw_alloc[i]), i),
                reverse=True,
            )
            for i in order:
                if leftover == 0:
                    break
                if counts[i] < len(buckets[i]):
                    counts[i] += 1
                    leftover -= 1

    chosen_indices: list[int] = []
    for intent in sorted(buckets.keys()):
        chosen_indices.extend(buckets[intent][: counts[intent]])
    chosen_indices.sort()
    return [records[idx] for idx in chosen_indices]


def _split_stats(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    intent_counts = Counter(str(r["intent"]) for r in records)
    slot_counts = [len(r["slots"]) for r in records]
    dup_slot_rows = sum(
        1
        for r in records
        if any(c > 1 for c in Counter(s for s, _ in r["slots"]).values())
    )
    freqs = list(intent_counts.values())
    return {
        "num_rows": len(records),
        "num_intents": len(intent_counts),
        "intent_count_min": min(freqs) if freqs else 0,
        "intent_count_median": statistics.median(freqs) if freqs else 0,
        "intent_count_max": max(freqs) if freqs else 0,
        "total_slots": sum(slot_counts),
        "rows_with_duplicate_slot_type": dup_slot_rows,
        "in_train_exact_count": sum(1 for r in records if r.get("in_train_exact", False)),
    }


def build_frozen_splits(
    *,
    raw_dir: Path,
    out_dir: Path,
    locales: tuple[str, ...] = ("hi-IN", "en-US"),
    fractions: tuple[tuple[str, float], ...] = DEFAULT_FRACTIONS,
    seed: int = 42,
) -> dict[str, Any]:
    """Freeze train/dev/test and stratified D4 subsets with SHA-256 verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}
    locale_reports: dict[str, Any] = {}

    for locale in locales:
        raw_path = raw_dir / f"{locale}.jsonl"
        examples = load_massive_locale(raw_path)
        train_utts = {ex.utt for ex in examples if ex.partition == "train"}

        by_part: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
        for ex in examples:
            if ex.partition not in by_part:
                raise ValueError(f"Unexpected partition {ex.partition!r} in {raw_path}")
            is_overlap = (ex.utt in train_utts) if ex.partition != "train" else False
            by_part[ex.partition].append(example_to_record(ex, in_train_exact=is_overlap))

        loc_dir = out_dir / locale
        split_outputs: dict[str, list[dict[str, Any]]] = {
            "train": by_part["train"],
            "dev": by_part["dev"],
            "test": by_part["test"],
        }
        for name, frac in fractions:
            split_outputs[name] = stratified_subset(by_part["train"], frac, seed=seed)

        loc_stats: dict[str, Any] = {}
        for split_name, rows in split_outputs.items():
            target_path = loc_dir / f"{split_name}.jsonl"
            write_jsonl(target_path, rows)
            rel_key = f"{locale}/{split_name}.jsonl"
            file_hashes[rel_key] = sha256_file(target_path)
            loc_stats[split_name] = _split_stats(rows)

        locale_reports[locale] = {
            "raw_sha256": sha256_file(raw_path),
            "splits": loc_stats,
        }

    manifest = {
        "dataset": "amazon-massive-1.1",
        "slot_format": "pairs",
        "subset_seed": seed,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "combined_sha256": combined_sha256(file_hashes),
        "file_sha256": dict(sorted(file_hashes.items())),
        "locales": locale_reports,
    }
    manifest_path = out_dir / "splits_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build frozen Phase 1 MASSIVE 1.1 splits.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/massive-1.1"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/massive-1.1"))
    parser.add_argument("--locales", nargs="+", default=["hi-IN", "en-US"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    manifest = build_frozen_splits(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        locales=tuple(args.locales),
        seed=args.seed,
    )
    print(f"Combined splits SHA-256: {manifest['combined_sha256']}")
    for loc, info in manifest["locales"].items():
        s = info["splits"]
        print(
            f"[{loc}] train={s['train']['num_rows']} (1%={s['train_1pct']['num_rows']}, "
            f"{s['train_1pct']['num_intents']} intents; "
            f"10%={s['train_10pct']['num_rows']}, {s['train_10pct']['num_intents']} intents) "
            f"dev={s['dev']['num_rows']} (overlap={s['dev']['in_train_exact_count']}) "
            f"test={s['test']['num_rows']} (overlap={s['test']['in_train_exact_count']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
