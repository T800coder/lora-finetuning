# Fresh Hand-Labelled Test Set (Decision A5)

This directory holds Ishitva's fresh **100–200 hand-labelled Hindi (`hi-IN`) and/or English (`en-US`) examples** used to guard against pretraining contamination of public MASSIVE 1.1 test utterances.

## Required JSONL Format

Place the finished file at `data/hand_labelled/hi_IN_fresh.jsonl` (and optionally `en_US_fresh.jsonl`) with one JSON object per line matching the processed split schema:

```json
{"id": "fresh_001", "locale": "hi-IN", "intent": "alarm_set", "utt": "कल सुबह छह बजे का अलार्म लगा दो", "slots": [["date", "कल"], ["time", "सुबह छह बजे"]]}
```

Rules:
- `intent`: must be one of the 60 MASSIVE 1.1 intent labels (`{scenario}_{intent}`).
- `slots`: ordered list of `[slot_type, surface_text]` pairs (`[]` if no slots), using the 55 MASSIVE 1.1 slot types and exact substrings from `utt`.
- Do not copy utterances from `data/raw/massive-1.1/` (verify zero overlap against `train`, `dev`, and `test`).
