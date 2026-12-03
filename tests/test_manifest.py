"""Tests for Requirement R7 run manifests and SHA-256 helpers."""

from __future__ import annotations

import json
from pathlib import Path

from lora_ft.manifest import combined_sha256, sha256_file, sha256_files, write_manifest


def test_combined_sha256_order_independent(tmp_path: Path) -> None:
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("hello", encoding="utf-8")
    f2.write_text("world", encoding="utf-8")

    h_forward = sha256_files([f1, f2], base_dir=tmp_path)
    h_reverse = sha256_files([f2, f1], base_dir=tmp_path)
    assert h_forward == h_reverse
    assert combined_sha256(h_forward) == combined_sha256(h_reverse)
    assert h_forward["a.txt"] == sha256_file(f1)


def test_write_manifest_contains_required_r7_fields(tmp_path: Path) -> None:
    data_file = tmp_path / "hi-IN.jsonl"
    data_file.write_text('{"id": "1"}\n', encoding="utf-8")
    out_path = tmp_path / "runs" / "manifest.json"

    written = write_manifest(
        out_path,
        run_name="unit_test_run",
        phase="P0",
        model_id="Qwen/Qwen3-1.7B-Base",
        config={"r": 16, "lr": 2e-4},
        seed=42,
        data_files=[data_file],
        data_base_dir=tmp_path,
    )
    assert written == out_path
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    for key in (
        "run_name",
        "phase",
        "timestamp_utc",
        "git_commit",
        "data_hash",
        "data_files",
        "model_id",
        "config",
        "seed",
        "environment",
    ):
        assert key in payload
    assert payload["seed"] == 42
    assert payload["model_id"] == "Qwen/Qwen3-1.7B-Base"
    assert payload["data_files"]["hi-IN.jsonl"] == sha256_file(data_file)
