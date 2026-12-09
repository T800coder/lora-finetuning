"""Unit tests for the Decision A5 hand-labelling kit and CSV validator."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from lora_ft.data.hand_labelled import (
    convert_and_validate_csv,
    generate_a5_kit,
    main,
    parse_slots_spec,
)
from lora_ft.data.splits import load_split_jsonl, write_jsonl


def _make_mini_splits(tmp_path: Path) -> Path:
    splits_dir = tmp_path / "processed"
    hi_dir = splits_dir / "hi-IN"

    train_rows = [
        {
            "id": "1",
            "locale": "hi-IN",
            "partition": "train",
            "scenario": "alarm",
            "intent": "alarm_set",
            "utt": "कल सुबह सात बजे का अलार्म लगाओ",
            "slots": [["date", "कल"], ["time", "सुबह सात बजे"]],
        },
        {
            "id": "2",
            "locale": "hi-IN",
            "partition": "train",
            "scenario": "weather",
            "intent": "weather_query",
            "utt": "मुंबई में आज मौसम कैसा है",
            "slots": [["place_name", "मुंबई"], ["date", "आज"]],
        },
    ]
    dev_rows = [
        {
            "id": "3",
            "locale": "hi-IN",
            "partition": "dev",
            "scenario": "alarm",
            "intent": "alarm_set",
            "utt": "छह बजे जगा दो",
            "slots": [["time", "छह बजे"]],
        }
    ]
    test_rows = [
        {
            "id": "4",
            "locale": "hi-IN",
            "partition": "test",
            "scenario": "weather",
            "intent": "weather_query",
            "utt": "दिल्ली में बारिश होगी क्या",
            "slots": [["place_name", "दिल्ली"], ["weather_descriptor", "बारिश"]],
        }
    ]

    write_jsonl(hi_dir / "train.jsonl", train_rows)
    write_jsonl(hi_dir / "dev.jsonl", dev_rows)
    write_jsonl(hi_dir / "test.jsonl", test_rows)
    return splits_dir


def test_parse_slots_spec_variants_and_errors() -> None:
    assert parse_slots_spec("") == []
    assert parse_slots_spec("   ") == []
    assert parse_slots_spec("time=छह बजे") == [["time", "छह बजे"]]
    assert parse_slots_spec("place_name=मुंबई | place_name=दिल्ली | date=कल") == [
        ["place_name", "मुंबई"],
        ["place_name", "दिल्ली"],
        ["date", "कल"],
    ]
    assert parse_slots_spec('[["time", "सुबह"], ["date", "कल"]]') == [
        ["time", "सुबह"],
        ["date", "कल"],
    ]

    with pytest.raises(ValueError, match="slot_type=value"):
        parse_slots_spec("time_only")
    with pytest.raises(ValueError, match="Extra|Empty|empty"):
        parse_slots_spec("time=छह |")
    with pytest.raises(ValueError, match="empty"):
        parse_slots_spec("time=")
    with pytest.raises(ValueError, match="Invalid JSON"):
        parse_slots_spec("[not json")


def test_generate_a5_kit_writes_cheatsheet_and_bom_csv(tmp_path: Path) -> None:
    splits_dir = _make_mini_splits(tmp_path)
    out_dir = tmp_path / "hand_labelled"

    summary = generate_a5_kit(
        splits_dir=splits_dir,
        out_dir=out_dir,
        locale="hi-IN",
        rows_per_intent=2,
    )
    assert summary["num_intents"] == 2
    assert summary["num_slot_types"] == 4
    assert summary["num_template_rows"] == 4

    cheatsheet = (out_dir / "INTENT_SLOT_CHEATSHEET.md").read_text(encoding="utf-8")
    assert "`alarm_set`" in cheatsheet
    assert "`weather_query`" in cheatsheet
    assert "`weather_descriptor`" in cheatsheet
    # Train-only hint: weather_descriptor only appeared in test.jsonl, not train.jsonl
    assert "| `weather` | `weather_query` | `place_name`, `date` |" in cheatsheet

    csv_path = out_dir / "hi_IN_fresh_template.csv"
    raw_bytes = csv_path.read_bytes()
    assert raw_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert [r["id"] for r in rows] == ["fresh_001", "fresh_002", "fresh_003", "fresh_004"]
    assert rows[0]["intent"] == "alarm_set"
    assert rows[0]["typical_slots_hint"] == "date, time"


def test_convert_and_validate_csv_success_and_skips_blank_rows(tmp_path: Path) -> None:
    splits_dir = _make_mini_splits(tmp_path)
    out_dir = tmp_path / "hand_labelled"
    generate_a5_kit(splits_dir=splits_dir, out_dir=out_dir, locale="hi-IN", rows_per_intent=2)

    csv_path = out_dir / "hi_IN_fresh_template.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    # Fill 2 of 4 rows (1 with duplicate slot types, 1 with empty slots); leave 2 blank
    rows[0]["utt"] = "पुणे से नाशिक तक कल सुबह सात बजे निकलना है"
    rows[0]["slots"] = "place_name=पुणे | place_name=नाशिक | date=कल | time=सुबह सात बजे"
    rows[2]["utt"] = "क्या अभी बाहर हल्की ठंड पड़ रही है"
    rows[2]["slots"] = ""

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    out_jsonl = out_dir / "hi_IN_fresh.jsonl"
    summary = convert_and_validate_csv(
        csv_path=csv_path,
        out_jsonl=out_jsonl,
        splits_dir=splits_dir,
        locale="hi-IN",
    )
    assert summary["n_rows"] == 2
    assert summary["unique_intents"] == 2
    assert summary["rows_with_slots"] == 1
    assert summary["rows_with_duplicate_slot_type"] == 1

    records = load_split_jsonl(out_jsonl)
    assert len(records) == 2
    assert records[0]["id"] == "fresh_001"
    assert records[0]["partition"] == "fresh_test"
    assert records[0]["scenario"] == "alarm"
    assert records[0]["in_train_exact"] is False
    assert json.loads(records[0]["target_json"]) == {
        "intent": "alarm_set",
        "slots": [
            ["place_name", "पुणे"],
            ["place_name", "नाशिक"],
            ["date", "कल"],
            ["time", "सुबह सात बजे"],
        ],
    }
    assert records[1]["slots"] == []


def test_convert_and_validate_csv_rejects_all_error_modes(tmp_path: Path) -> None:
    splits_dir = _make_mini_splits(tmp_path)
    csv_path = tmp_path / "bad.csv"
    bad_rows = [
        {
            "id": "r1",
            "intent": "nonexistent_intent",
            "utt": "एक नया वाक्य लिखो",
            "slots": "fake_slot=नया",
        },
        {
            "id": "r2",
            "intent": "alarm_set",
            "utt": "सुबह आठ बजे उठना है",
            "slots": "time=नौ बजे",
        },
        {
            "id": "r3",
            "intent": "weather_query",
            "utt": "  दिल्ली में   बारिश होगी क्या ",  # overlaps test.jsonl after normalization
            "slots": "place_name=दिल्ली",
        },
        {
            "id": "r4",
            "intent": "alarm_set",
            "utt": "अलार्म बंद करो अब",
            "slots": "",
        },
        {
            "id": "r5",
            "intent": "alarm_set",
            "utt": "अलार्म बंद करो अब",  # duplicate within CSV
            "slots": "",
        },
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "intent", "utt", "slots"])
        writer.writeheader()
        writer.writerows(bad_rows)

    out_jsonl = tmp_path / "should_not_exist.jsonl"
    with pytest.raises(ValueError) as exc_info:
        convert_and_validate_csv(
            csv_path=csv_path,
            out_jsonl=out_jsonl,
            splits_dir=splits_dir,
            locale="hi-IN",
        )

    msg = str(exc_info.value)
    assert "unknown intent 'nonexistent_intent'" in msg
    assert "unknown slot_type 'fake_slot'" in msg
    assert "not an exact substring" in msg
    assert "already exists in MASSIVE" in msg
    assert "duplicate utterance within fresh CSV" in msg
    assert not out_jsonl.exists()


def test_cli_main_generate_and_validate(tmp_path: Path) -> None:
    splits_dir = _make_mini_splits(tmp_path)
    out_dir = tmp_path / "hand_labelled"

    rc_gen = main(
        [
            "generate-kit",
            "--splits-dir",
            str(splits_dir),
            "--out-dir",
            str(out_dir),
            "--rows-per-intent",
            "1",
        ]
    )
    assert rc_gen == 0

    csv_path = out_dir / "hi_IN_fresh_template.csv"
    rc_empty = main(
        [
            "validate-csv",
            "--csv",
            str(csv_path),
            "--out-jsonl",
            str(out_dir / "hi_IN_fresh.jsonl"),
            "--splits-dir",
            str(splits_dir),
        ]
    )
    assert rc_empty == 1
