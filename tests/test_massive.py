"""Tests for Amazon MASSIVE 1.1 extraction, slot parsing, and duplicate-slot inspection."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from lora_ft.data.massive import (
    extract_massive,
    inspect_locale_integrity,
    load_massive_locale,
    parse_annot_utt,
)


def test_parse_annot_utt_handles_colons_hindi_and_duplicates() -> None:
    plain, slots = parse_annot_utt("wake me up at [time : 9:30 am] on [date : friday]")
    assert plain == "wake me up at 9:30 am on friday"
    assert slots == [("time", "9:30 am"), ("date", "friday")]

    hi_plain, hi_slots = parse_annot_utt(
        "[place_name : मुंबई] से [place_name : दिल्ली] के लिए [time : सुबह 8 बजे]"
    )
    assert hi_plain == "मुंबई से दिल्ली के लिए सुबह 8 बजे"
    assert hi_slots == [
        ("place_name", "मुंबई"),
        ("place_name", "दिल्ली"),
        ("time", "सुबह 8 बजे"),
    ]

    no_slot_plain, no_slots = parse_annot_utt("क्या हाल है")
    assert no_slot_plain == "क्या हाल है"
    assert no_slots == []


def _write_synthetic_massive_tar(tar_path: Path, rows_by_locale: dict[str, list[dict]]) -> None:
    with tarfile.open(tar_path, mode="w:gz") as tf:
        for locale, rows in rows_by_locale.items():
            payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode("utf-8")
            info = tarfile.TarInfo(name=f"1.1/data/{locale}.jsonl")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))


def test_extract_and_inspect_duplicate_slots(tmp_path: Path) -> None:
    tar_path = tmp_path / "massive.tar.gz"
    hi_rows = [
        {
            "id": "1",
            "locale": "hi-IN",
            "partition": "train",
            "scenario": "transport",
            "intent": "transport_ticket",
            "utt": "मुंबई से दिल्ली की ट्रेन बुक करो",
            "annot_utt": "[place_name : मुंबई] से [place_name : दिल्ली] की ट्रेन बुक करो",
        },
        {
            "id": "2",
            "locale": "hi-IN",
            "partition": "dev",
            "scenario": "alarm",
            "intent": "alarm_set",
            "utt": "सुबह सात बजे अलार्म लगाओ",
            "annot_utt": "[time : सुबह सात बजे] अलार्म लगाओ",
        },
        {
            "id": "3",
            "locale": "hi-IN",
            "partition": "test",
            "scenario": "general",
            "intent": "general_greet",
            "utt": "नमस्ते",
            "annot_utt": "नमस्ते",
        },
    ]
    _write_synthetic_massive_tar(tar_path, {"hi-IN": hi_rows})

    out_dir = tmp_path / "extracted"
    paths = extract_massive(tar_path, out_dir, locales=("hi-IN",))
    assert "hi-IN" in paths and paths["hi-IN"].exists()
    assert (out_dir / "data_manifest.json").exists()

    examples = load_massive_locale(paths["hi-IN"])
    assert len(examples) == 3
    assert examples[0].has_duplicate_slot_type is True
    assert json.loads(examples[0].to_target_json("pairs")) == {
        "intent": "transport_ticket",
        "slots": [["place_name", "मुंबई"], ["place_name", "दिल्ली"]],
    }
    # Verify dict representation loses the first place_name
    assert json.loads(examples[0].to_target_json("dict")) == {
        "intent": "transport_ticket",
        "slots": {"place_name": "दिल्ली"},
    }

    report = inspect_locale_integrity(examples, expected_locale="hi-IN")
    assert report["locale_ok"] is True
    assert report["annotation_alignment_mismatch_count"] == 0
    assert report["duplicate_slots"]["rows_with_any_slot"] == 2
    assert report["duplicate_slots"]["rows_with_repeated_slot_type"] == 1
    assert report["duplicate_slots"]["rows_with_repeated_slot_distinct_values"] == 1
    assert report["duplicate_slots"]["recommended_slot_format"] == "pairs"


def test_extract_rejects_path_traversal(tmp_path: Path) -> None:
    tar_path = tmp_path / "evil.tar.gz"
    with tarfile.open(tar_path, mode="w:gz") as tf:
        data = b"{}"
        info = tarfile.TarInfo(name="../hi-IN.jsonl")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    with pytest.raises(ValueError, match="Unsafe tar member"):
        extract_massive(tar_path, tmp_path / "out", locales=("hi-IN",))


def test_download_massive_rejects_corrupt_official_tarball(tmp_path: Path) -> None:
    from lora_ft.data.massive import DEFAULT_TARBALL_NAME, download_massive

    corrupt_tar = tmp_path / DEFAULT_TARBALL_NAME
    corrupt_tar.write_bytes(b"corrupt tarball bytes")
    with pytest.raises(ValueError, match="Tarball SHA-256 mismatch"):
        download_massive(tmp_path, force=False)
