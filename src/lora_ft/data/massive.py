"""Direct Amazon MASSIVE 1.1 downloader, hash verifier, and duplicate-slot inspector."""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from lora_ft.manifest import combined_sha256, sha256_file

MASSIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
DEFAULT_TARBALL_NAME = "amazon-massive-dataset-1.1.tar.gz"
EXPECTED_TARBALL_SHA256 = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
EXPECTED_LOCALE_SHA256: dict[str, str] = {
    "en-US": "c70f75c6a543a26e249ec383df67733ad9b1066f6c0406c2e04a3f03356e407e",
    "hi-IN": "5ec38fdc3a424ba4ce85de7f8c2ac0a3a8838417f1df60a4a8cc5ea4fd1e700c",
}
EXPECTED_SPLIT_COUNTS: dict[str, int] = {"train": 11514, "dev": 2033, "test": 2974}
EXPECTED_NUM_INTENTS = 60
EXPECTED_NUM_SLOTS = 55

# MASSIVE annot_utt encodes spans as `[slot_type : slot_value]`.
# Stopping the slot name at the first `:` preserves colons inside values like `[time : 9:30 am]`.
_SLOT_PATTERN = re.compile(r"\[([^\[\]:]+?)\s*:\s*([^\[\]]*?)\]")


@dataclass(frozen=True)
class MassiveExample:
    """Parsed row from an Amazon MASSIVE 1.1 locale JSONL file."""

    id: str
    locale: str
    partition: str
    scenario: str
    intent: str
    utt: str
    annot_utt: str
    slots: tuple[tuple[str, str], ...]
    reconstructed_utt: str

    @property
    def has_duplicate_slot_type(self) -> bool:
        counts = Counter(slot_type for slot_type, _ in self.slots)
        return any(count > 1 for count in counts.values())

    def to_target_json(self, slot_format: str = "pairs") -> str:
        """Serialize target label as JSON in `pairs` (lossless) or `dict` (lossy on duplicates)."""
        if slot_format == "pairs":
            payload: dict[str, Any] = {
                "intent": self.intent,
                "slots": [[slot, val] for slot, val in self.slots],
            }
        elif slot_format == "dict":
            payload = {
                "intent": self.intent,
                "slots": {slot: val for slot, val in self.slots},
            }
        else:
            raise ValueError(f"Unsupported slot_format: {slot_format!r}")
        return json.dumps(payload, ensure_ascii=False)


def parse_annot_utt(annot_utt: str) -> tuple[str, list[tuple[str, str]]]:
    """Extract ordered `(slot_type, slot_value)` pairs and reconstructed plain text."""
    slots: list[tuple[str, str]] = []

    def _replace(match: re.Match[str]) -> str:
        slot_type = match.group(1).strip()
        raw_value = match.group(2)
        slots.append((slot_type, raw_value.strip()))
        return raw_value

    reconstructed = _SLOT_PATTERN.sub(_replace, annot_utt)
    return reconstructed, slots


def download_massive(
    dest_dir: Path | str,
    *,
    url: str = MASSIVE_URL,
    force: bool = False,
    timeout_sec: int = 60,
    verify_official_sha256: bool = True,
) -> Path:
    """Download the official MASSIVE 1.1 tarball atomically and record its SHA-256."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    tar_path = dest / DEFAULT_TARBALL_NAME
    sha_path = dest / f"{DEFAULT_TARBALL_NAME}.sha256"

    if tar_path.exists() and not force:
        digest = sha256_file(tar_path)
        if verify_official_sha256 and url == MASSIVE_URL and digest != EXPECTED_TARBALL_SHA256:
            raise ValueError(
                f"Tarball SHA-256 mismatch for {tar_path}: "
                f"expected {EXPECTED_TARBALL_SHA256}, got {digest}"
            )
        if sha_path.exists():
            recorded = sha_path.read_text(encoding="utf-8").strip().split()[0]
            if recorded != digest:
                raise ValueError(
                    f"Existing tarball checksum mismatch for {tar_path}: "
                    f"expected {recorded}, got {digest}"
                )
        else:
            sha_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
        return tar_path

    tmp_path = tar_path.with_suffix(tar_path.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout_sec) as resp:
        resp.raise_for_status()
        total_bytes = int(resp.headers.get("Content-Length", 0))
        with (
            tmp_path.open("wb") as out_f,
            tqdm(
                total=total_bytes or None,
                unit="B",
                unit_scale=True,
                desc="Downloading MASSIVE 1.1",
            ) as pbar,
        ):
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    out_f.write(chunk)
                    pbar.update(len(chunk))

    tmp_path.replace(tar_path)
    digest = sha256_file(tar_path)
    if verify_official_sha256 and url == MASSIVE_URL and digest != EXPECTED_TARBALL_SHA256:
        raise ValueError(
            f"Downloaded tarball SHA-256 mismatch for {tar_path}: "
            f"expected {EXPECTED_TARBALL_SHA256}, got {digest}"
        )
    sha_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
    return tar_path


def extract_massive(
    tar_path: Path | str,
    extract_dir: Path | str,
    *,
    locales: tuple[str, ...] = ("hi-IN", "en-US"),
    force: bool = False,
) -> dict[str, Path]:
    """Extract requested `<locale>.jsonl` files safely from the MASSIVE tarball."""
    archive = Path(tar_path)
    out_dir = Path(extract_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = {f"{loc}.jsonl": loc for loc in locales}
    extracted: dict[str, Path] = {}

    if not force and all((out_dir / fname).exists() for fname in wanted):
        for fname, loc in wanted.items():
            extracted[loc] = out_dir / fname
        return extracted

    with tarfile.open(archive, mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
            basename = member_path.name
            if basename not in wanted:
                continue
            locale = wanted[basename]
            target_file = out_dir / basename
            src = tf.extractfile(member)
            if src is None:
                raise RuntimeError(f"Could not read tar member {member.name!r}")
            tmp_file = target_file.with_suffix(".jsonl.part")
            with src, tmp_file.open("wb") as dst:
                dst.write(src.read())
            tmp_file.replace(target_file)
            extracted[locale] = target_file

    missing = [loc for loc in locales if loc not in extracted]
    if missing:
        raise FileNotFoundError(
            f"Requested locales {missing} not found inside archive {archive}"
        )

    file_hashes = {loc: sha256_file(path) for loc, path in sorted(extracted.items())}
    manifest_payload = {
        "dataset": "amazon-massive-1.1",
        "source_url": MASSIVE_URL,
        "tarball": archive.name,
        "tarball_sha256": sha256_file(archive),
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "locale_sha256": file_hashes,
        "combined_locale_sha256": combined_sha256(file_hashes),
    }
    (out_dir / "data_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return extracted


def load_massive_locale(jsonl_path: Path | str) -> list[MassiveExample]:
    """Load and parse a MASSIVE 1.1 `<locale>.jsonl` file."""
    path = Path(jsonl_path)
    examples: list[MassiveExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            for req in ("id", "locale", "partition", "scenario", "intent", "utt", "annot_utt"):
                if req not in row:
                    raise KeyError(f"Missing required field {req!r} at {path}:{line_no}")
            reconstructed, slots = parse_annot_utt(row["annot_utt"])
            examples.append(
                MassiveExample(
                    id=str(row["id"]),
                    locale=str(row["locale"]),
                    partition=str(row["partition"]),
                    scenario=str(row["scenario"]),
                    intent=str(row["intent"]),
                    utt=str(row["utt"]),
                    annot_utt=str(row["annot_utt"]),
                    slots=tuple(slots),
                    reconstructed_utt=reconstructed,
                )
            )
    return examples


def inspect_locale_integrity(
    examples: list[MassiveExample],
    *,
    expected_locale: str | None = None,
    max_sample_duplicates: int = 5,
) -> dict[str, Any]:
    """Validate MASSIVE split counts, annotation alignment, and duplicate-slot rates."""
    partition_counts = Counter(ex.partition for ex in examples)
    intents = sorted({ex.intent for ex in examples})
    slot_types = sorted({slot_type for ex in examples for slot_type, _ in ex.slots})
    locales_seen = sorted({ex.locale for ex in examples})

    alignment_mismatches: list[dict[str, str]] = []
    empty_utt_ids: list[str] = []
    empty_intent_ids: list[str] = []

    by_partition_utts: dict[str, set[str]] = {"train": set(), "dev": set(), "test": set()}
    within_partition_dups: Counter[str] = Counter()

    rows_with_slots = 0
    rows_with_dup_slot_type = 0
    rows_with_dup_slot_distinct_values = 0
    dup_by_partition: Counter[str] = Counter()
    dup_slot_type_counts: Counter[str] = Counter()
    dup_examples: list[dict[str, Any]] = []

    for ex in examples:
        if not ex.utt.strip():
            empty_utt_ids.append(ex.id)
        if not ex.intent.strip():
            empty_intent_ids.append(ex.id)
        if ex.reconstructed_utt != ex.utt:
            if len(alignment_mismatches) < 10:
                alignment_mismatches.append(
                    {
                        "id": ex.id,
                        "partition": ex.partition,
                        "utt": ex.utt,
                        "reconstructed_utt": ex.reconstructed_utt,
                        "annot_utt": ex.annot_utt,
                    }
                )

        if ex.partition in by_partition_utts:
            if ex.utt in by_partition_utts[ex.partition]:
                within_partition_dups[ex.partition] += 1
            by_partition_utts[ex.partition].add(ex.utt)

        if ex.slots:
            rows_with_slots += 1
            slot_counter = Counter(slot_type for slot_type, _ in ex.slots)
            repeated = [s for s, c in slot_counter.items() if c > 1]
            if repeated:
                rows_with_dup_slot_type += 1
                dup_by_partition[ex.partition] += 1
                for s in repeated:
                    dup_slot_type_counts[s] += 1
                by_slot: dict[str, list[str]] = {}
                for s, val in ex.slots:
                    by_slot.setdefault(s, []).append(val)
                has_distinct_vals = any(len(set(by_slot[s])) > 1 for s in repeated)
                if has_distinct_vals:
                    rows_with_dup_slot_distinct_values += 1
                if len(dup_examples) < max_sample_duplicates:
                    dup_examples.append(
                        {
                            "id": ex.id,
                            "partition": ex.partition,
                            "intent": ex.intent,
                            "utt": ex.utt,
                            "slots": [[s, v] for s, v in ex.slots],
                        }
                    )

    alignment_mismatch_count = sum(1 for ex in examples if ex.reconstructed_utt != ex.utt)
    total = len(examples)
    dup_pct = (100.0 * rows_with_dup_slot_type / total) if total else 0.0
    dup_among_slotted_pct = (
        (100.0 * rows_with_dup_slot_type / rows_with_slots) if rows_with_slots else 0.0
    )

    cross_split_overlap = {
        "train_dev": len(by_partition_utts["train"] & by_partition_utts["dev"]),
        "train_test": len(by_partition_utts["train"] & by_partition_utts["test"]),
        "dev_test": len(by_partition_utts["dev"] & by_partition_utts["test"]),
    }

    split_counts_match = all(
        partition_counts.get(split, 0) == expected
        for split, expected in EXPECTED_SPLIT_COUNTS.items()
    )
    locale_ok = (expected_locale is None) or (locales_seen == [expected_locale])

    recommended_slot_format = "pairs" if rows_with_dup_slot_type > 0 else "dict"

    return {
        "locale": expected_locale or (locales_seen[0] if len(locales_seen) == 1 else locales_seen),
        "locales_seen": locales_seen,
        "locale_ok": locale_ok,
        "total_rows": total,
        "partition_counts": dict(partition_counts),
        "expected_partition_counts": EXPECTED_SPLIT_COUNTS,
        "split_counts_match_expected": split_counts_match,
        "num_intents": len(intents),
        "num_slot_types": len(slot_types),
        "intent_count_matches_expected": len(intents) == EXPECTED_NUM_INTENTS,
        "slot_count_matches_expected": len(slot_types) == EXPECTED_NUM_SLOTS,
        "empty_utt_count": len(empty_utt_ids),
        "empty_intent_count": len(empty_intent_ids),
        "annotation_alignment_mismatch_count": alignment_mismatch_count,
        "annotation_alignment_mismatch_samples": alignment_mismatches,
        "within_partition_duplicate_utt_counts": dict(within_partition_dups),
        "cross_split_exact_utt_overlap": cross_split_overlap,
        "duplicate_slots": {
            "rows_with_any_slot": rows_with_slots,
            "rows_with_repeated_slot_type": rows_with_dup_slot_type,
            "rows_with_repeated_slot_distinct_values": rows_with_dup_slot_distinct_values,
            "pct_all_rows_with_repeated_slot_type": round(dup_pct, 3),
            "pct_slotted_rows_with_repeated_slot_type": round(dup_among_slotted_pct, 3),
            "by_partition": dict(dup_by_partition),
            "top_repeated_slot_types": dup_slot_type_counts.most_common(15),
            "sample_examples": dup_examples,
            "recommended_slot_format": recommended_slot_format,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download, verify, and inspect Amazon MASSIVE 1.1 for hi-IN and en-US."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/massive-1.1"))
    parser.add_argument(
        "--locales",
        nargs="+",
        default=["hi-IN", "en-US"],
        help="Locales to extract and inspect (default: hi-IN en-US).",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=Path("runs/phase0/massive_inspection.json"),
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    data_dir: Path = args.data_dir
    locales = tuple(args.locales)

    tar_path = data_dir / DEFAULT_TARBALL_NAME
    if not args.skip_download:
        tar_path = download_massive(data_dir, force=args.force)
    elif not tar_path.exists() and not all(
        (data_dir / f"{loc}.jsonl").exists() for loc in locales
    ):
        raise FileNotFoundError(
            f"Neither {tar_path} nor extracted locale files exist in {data_dir}"
        )

    if tar_path.exists():
        locale_paths = extract_massive(tar_path, data_dir, locales=locales, force=args.force)
        tar_sha = sha256_file(tar_path)
    else:
        locale_paths = {loc: data_dir / f"{loc}.jsonl" for loc in locales}
        tar_sha = None

    reports: dict[str, Any] = {}
    locale_hashes: dict[str, str] = {}
    for loc, path in locale_paths.items():
        locale_hashes[loc] = sha256_file(path)
        if loc in EXPECTED_LOCALE_SHA256 and locale_hashes[loc] != EXPECTED_LOCALE_SHA256[loc]:
            raise ValueError(
                f"Locale SHA-256 mismatch for {loc}: "
                f"expected {EXPECTED_LOCALE_SHA256[loc]}, got {locale_hashes[loc]}"
            )
        examples = load_massive_locale(path)
        reports[loc] = inspect_locale_integrity(examples, expected_locale=loc)

    summary = {
        "dataset": "amazon-massive-1.1",
        "tarball_sha256": tar_sha,
        "locale_sha256": locale_hashes,
        "combined_locale_sha256": combined_sha256(locale_hashes),
        "inspections": reports,
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    for loc, rep in reports.items():
        dup = rep["duplicate_slots"]
        print(
            f"[{loc}] rows={rep['total_rows']} splits={rep['partition_counts']} "
            f"intents={rep['num_intents']} slots={rep['num_slot_types']} "
            f"align_mismatch={rep['annotation_alignment_mismatch_count']} "
            f"dup_slot_rows={dup['rows_with_repeated_slot_type']} "
            f"({dup['pct_all_rows_with_repeated_slot_type']}% all / "
            f"{dup['pct_slotted_rows_with_repeated_slot_type']}% slotted) "
            f"-> recommended={dup['recommended_slot_format']}"
        )
    print(f"Saved inspection report to {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
