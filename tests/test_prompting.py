"""Unit tests for Phase 2B zero-shot and few-shot prompting baselines."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import lora_ft.baselines.prompting as prompting_mod
from lora_ft.baselines.prompting import (
    extract_first_json_line,
    format_prompt,
    run_prompting_baseline,
    sample_few_shot_demos,
)
from lora_ft.data.splits import write_jsonl


def test_sample_few_shot_demos_diverse_and_deterministic() -> None:
    records = [
        {"id": "1", "intent": "alarm_set", "utt": "a", "slots": [], "target_json": "{}"},
        {
            "id": "2",
            "intent": "transport_ticket",
            "utt": "b",
            "slots": [["place_name", "x"], ["place_name", "y"]],
            "target_json": "{}",
        },
        {
            "id": "3",
            "intent": "weather_query",
            "utt": "c",
            "slots": [["date", "today"]],
            "target_json": "{}",
        },
        {
            "id": "4",
            "intent": "music_play",
            "utt": "d",
            "slots": [["song_name", "z"]],
            "target_json": "{}",
        },
    ]
    d1 = sample_few_shot_demos(records, k=3, seed=42)
    d2 = sample_few_shot_demos(records, k=3, seed=42)
    assert d1 == d2
    assert len(d1) == 3
    assert len({d["intent"] for d in d1}) == 3
    assert any(len(d["slots"]) == 0 for d in d1)
    assert any(len(d["slots"]) >= 2 for d in d1)


def test_format_prompt_and_extract_first_json_line() -> None:
    demos = [{"utt": "hi", "target_json": '{"intent": "general_greet", "slots": []}'}]
    prompt = format_prompt(
        "set alarm",
        locale="en-US",
        intents=["general_greet", "alarm_set"],
        demos=demos,
    )
    assert "alarm_set, general_greet" in prompt
    assert 'Utterance: hi\nJSON:\n{"intent": "general_greet", "slots": []}' in prompt
    assert prompt.endswith("Utterance: set alarm\nJSON:\n")

    assert (
        extract_first_json_line('  {"intent": "alarm_set", "slots": []}\n\nUtterance: x')
        == '{"intent": "alarm_set", "slots": []}'
    )
    fenced = '```json\n{"intent": "alarm_set", "slots": []}\n```'
    assert extract_first_json_line(fenced) == '{"intent": "alarm_set", "slots": []}'

    multiline = '{\n  "intent": "alarm_set",\n  "slots": [["time", "7 am"]]\n}\nUtterance: next'
    parsed = json.loads(extract_first_json_line(multiline))
    assert parsed == {"intent": "alarm_set", "slots": [["time", "7 am"]]}


def test_run_prompting_baseline_mocked_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    splits_dir = tmp_path / "splits"
    locale_dir = splits_dir / "hi-IN"
    rows = [
        {
            "id": "1",
            "intent": "alarm_set",
            "utt": "अलार्म लगाओ",
            "slots": [],
            "target_json": '{"intent": "alarm_set", "slots": []}',
            "in_train_exact": False,
        },
        {
            "id": "2",
            "intent": "general_greet",
            "utt": "नमस्ते",
            "slots": [],
            "target_json": '{"intent": "general_greet", "slots": []}',
            "in_train_exact": True,
        },
    ]
    write_jsonl(locale_dir / "train.jsonl", rows)
    write_jsonl(locale_dir / "dev.jsonl", rows)
    write_jsonl(locale_dir / "test.jsonl", rows)

    class _FakeModel:
        pass

    class _FakeTok:
        pass

    monkeypatch.setattr(
        prompting_mod,
        "_load_lm_and_tokenizer",
        lambda *args, **kwargs: (_FakeModel(), _FakeTok(), "fake/model"),
    )

    def _fake_generate(model, tok, prompts, **kwargs):
        outs = [
            '{"intent": "alarm_set", "slots": []}\n\nUtterance: ignore',
            '{"intent": "general_greet", "slots": []}',
        ]
        return outs[: len(prompts)], {
            "inference_sec": 0.1,
            "ms_per_1k_examples": 50.0,
            "examples_per_sec": 20.0,
            "peak_vram_allocated_gib": 4.2,
        }

    monkeypatch.setattr(prompting_mod, "generate_batched", _fake_generate)

    out_dir = tmp_path / "out"
    summaries = run_prompting_baseline(
        model_id="meta-llama/Llama-3.2-3B",
        splits_dir=splits_dir,
        out_dir=out_dir,
        locales=("hi-IN",),
        k_shot=1,
        seeds=(42, 43),
        local_models_dir=None,
    )
    assert summaries["hi-IN"]["test_full"]["exact_match"]["mean"] == 1.0
    assert summaries["hi-IN"]["test_dedup_unseen"]["exact_match"]["mean"] == 1.0
    assert (out_dir / "hi-IN" / "test_summary.json").exists()
    assert (out_dir / "hi-IN" / "manifest.json").exists()
