"""Decision A5 fresh hand-labelled test set kit: cheatsheet, CSV template, and validator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lora_ft.data.splits import load_split_jsonl, write_jsonl
from lora_ft.manifest import sha256_file

SLOT_GLOSSES: dict[str, str] = {
    "alarm_type": "Kind of alarm or reminder sound/label",
    "app_name": "Application or software name (e.g., WhatsApp, Spotify)",
    "artist_name": "Singer, band, or music composer",
    "audiobook_author": "Author of an audiobook",
    "audiobook_name": "Title of an audiobook",
    "business_name": "Named shop, restaurant, bank, or company",
    "business_type": "Category of place/business (e.g., cafe, pharmacy, bank)",
    "change_amount": "Numeric or relative step for volume/brightness/temperature",
    "coffee_type": "Type of coffee drink (e.g., espresso, latte)",
    "color_type": "Colour name (e.g., नीली, लाल)",
    "cooking_type": "Cooking method (e.g., boil, bake, fry)",
    "currency_name": "Currency unit or symbol (e.g., रुपये, डॉलर, INR)",
    "date": "Calendar date or day expression (e.g., कल, अगले सोमवार, 15 अगस्त)",
    "definition_word": "Word or phrase whose meaning is requested",
    "device_type": "Smart device or appliance (e.g., टीवी, लाइट, एसी, फ़ोन)",
    "drink_type": "Beverage name (e.g., चाय, पानी, जूस)",
    "email_address": "Email address",
    "email_folder": "Mailbox folder name (e.g., इनबॉक्स, स्पैम)",
    "event_name": "Calendar event, meeting, reminder, or task title",
    "food_type": "Dish or food item (e.g., पनीर टिक्का, समोसा, पिज़्ज़ा)",
    "game_name": "Specific video/board game title",
    "game_type": "Genre or category of game",
    "general_frequency": "Repeat schedule (e.g., हर रोज़, हर हफ्ते)",
    "house_place": "Room or area in a home (e.g., बेडरूम, किचन, लिविंग रूम)",
    "ingredient": "Recipe ingredient (e.g., टमाटर, अदरक, चीनी)",
    "joke_type": "Topic or style of joke",
    "list_name": "Name of a shopping or to-do list (e.g., ग्रोसरी, काम की सूची)",
    "meal_type": "Meal slot (e.g., नाश्ता, लंच, डिनर)",
    "media_type": "Medium/platform/format (e.g., ट्विटर, पॉडकास्ट, न्यूज़)",
    "movie_name": "Film title",
    "movie_type": "Movie genre (e.g., कॉमेडी, थ्रिलर)",
    "music_album": "Music album title",
    "music_descriptor": "Non-genre music qualifier (e.g., लेटेस्ट, सुकून भरा)",
    "music_genre": "Music style/genre (e.g., क्लासिकल, रैप, सूफी)",
    "news_topic": "News subject or category (e.g., क्रिकेट, राजनीति, टेक)",
    "order_type": "Delivery or pickup mode (e.g., डिलीवरी, टेकअवे)",
    "person": "Person name (e.g., राहुल, प्रिया, माँ)",
    "personal_info": "Contact/account field (e.g., फ़ोन नंबर, ईमेल, पता)",
    "place_name": "City, state, country, or landmark (e.g., मुंबई, दिल्ली, इंडिया गेट)",
    "player_setting": "Playback action/state (e.g., पॉज़, अगला, रीपीट, शफ़ल)",
    "playlist_name": "User playlist title",
    "podcast_descriptor": "Podcast qualifier (e.g., नया एपिसोड)",
    "podcast_name": "Podcast title",
    "radio_name": "Radio station or FM channel name",
    "relation": "Family/social relationship (e.g., भाई, दोस्त, मम्मी)",
    "song_name": "Song track title",
    "sport_type": "Sport name (e.g., क्रिकेट, बैडमिंटन)",
    "time": "Clock time or duration (e.g., सात बजे, आधा घंटा)",
    "time_zone": "Time zone name/code (e.g., IST, PST)",
    "timeofday": "Part of day without exact clock (e.g., सुबह, शाम, दोपहर)",
    "transport_agency": "Airline, cab, or transit operator (e.g., इंडिगो, उबर, IRCTC)",
    "transport_descriptor": "Route/traffic qualifier (e.g., सबसे तेज़, कम ट्रैफ़िक)",
    "transport_name": "Named train/flight/route (e.g., राजधानी एक्सप्रेस)",
    "transport_type": "Vehicle or mode (e.g., ट्रेन, मेट्रो, बस, कैब, फ़्लाइट)",
    "weather_descriptor": "Weather condition (e.g., बारिश, धूप, ठंड, कोहरा)",
}


def normalize_utt(utt: str) -> str:
    """Normalize whitespace and casing for overlap/deduplication checks."""
    return " ".join(utt.strip().lower().split())


@dataclass(frozen=True)
class MassiveTaxonomy:
    """Canonical MASSIVE intent/slot taxonomy and split utterances for a locale."""

    intent_to_scenario: dict[str, str]
    valid_slot_types: set[str]
    intent_top_slots: dict[str, list[str]]
    existing_utts_norm: set[str]


def extract_massive_taxonomy(splits_dir: Path, locale: str = "hi-IN") -> MassiveTaxonomy:
    """Extract intents, slot types, train-only slot hints, and all split utterances."""
    locale_dir = splits_dir / locale
    if not locale_dir.exists():
        raise FileNotFoundError(f"Processed locale directory not found: {locale_dir}")

    intent_to_scenario: dict[str, str] = {}
    valid_slot_types: set[str] = set()
    slot_counts_by_intent: dict[str, Counter[str]] = defaultdict(Counter)
    existing_utts_norm: set[str] = set()

    for split_name in ("train", "dev", "test"):
        split_path = locale_dir / f"{split_name}.jsonl"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split file: {split_path}")
        records = load_split_jsonl(split_path)
        for rec in records:
            intent = str(rec["intent"]).strip()
            scenario = str(rec["scenario"]).strip()
            intent_to_scenario[intent] = scenario
            existing_utts_norm.add(normalize_utt(str(rec["utt"])))
            for item in rec.get("slots", ()):
                slot_type = str(item[0]).strip()
                valid_slot_types.add(slot_type)
                if split_name == "train":
                    slot_counts_by_intent[intent][slot_type] += 1

    intent_top_slots: dict[str, list[str]] = {}
    for intent in sorted(intent_to_scenario.keys()):
        top = [st for st, _ in slot_counts_by_intent[intent].most_common(4)]
        intent_top_slots[intent] = top

    return MassiveTaxonomy(
        intent_to_scenario=intent_to_scenario,
        valid_slot_types=valid_slot_types,
        intent_top_slots=intent_top_slots,
        existing_utts_norm=existing_utts_norm,
    )


def parse_slots_spec(raw: str) -> list[list[str]]:
    """Parse ``slot_type=value | slot_type=value`` or JSON ``[[type, value], ...]``."""
    text = raw.strip()
    if not text:
        return []

    if text.startswith("["):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in slots column: {exc.msg}") from exc
        if not isinstance(obj, list):
            raise ValueError("JSON slots value must be a list of [slot_type, value] pairs")
        parsed: list[list[str]] = []
        for idx, item in enumerate(obj):
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or not isinstance(item[0], str)
                or not isinstance(item[1], str)
            ):
                raise ValueError(f"Slot item {idx} must be a [string, string] pair")
            st, val = item[0].strip(), item[1].strip()
            if not st or not val:
                raise ValueError(f"Slot item {idx} has empty slot_type or value")
            parsed.append([st, val])
        return parsed

    parsed_pairs: list[list[str]] = []
    segments = text.split("|")
    for idx, seg in enumerate(segments):
        part = seg.strip()
        if not part:
            raise ValueError(f"Empty slot segment at position {idx + 1} (extra '|')")
        if "=" not in part:
            raise ValueError(f"Slot segment {part!r} must use 'slot_type=value' syntax")
        slot_type, value = part.split("=", maxsplit=1)
        st = slot_type.strip()
        val = value.strip()
        if not st or not val:
            raise ValueError(f"Slot segment {part!r} has empty slot_type or value")
        parsed_pairs.append([st, val])
    return parsed_pairs


def _render_cheatsheet_markdown(taxonomy: MassiveTaxonomy, locale: str) -> str:
    by_scenario: dict[str, list[str]] = defaultdict(list)
    for intent, scenario in taxonomy.intent_to_scenario.items():
        by_scenario[scenario].append(intent)

    lines: list[str] = [
        f"# Decision A5 Annotation Cheatsheet ({locale})",
        "",
        "Use this guide alongside `hi_IN_fresh_template.csv` to create a fresh, "
        "uncontaminated test set of **100–200 natural Hindi commands**.",
        "",
        "## Rules & Tips",
        "",
        "1. **Write from scratch in natural Devanagari Hindi** — speak aloud what you would "
        'say to a voice assistant (e.g., *"कल सुबह साढ़े छह बजे का अलार्म लगा दो"*). '
        "Do **not** copy utterances from MASSIVE (`data/raw/massive-1.1/`) and do **not** "
        "generate them with an LLM.",
        "2. **Use `slot_type=value | slot_type=value` in the `slots` column** (or leave "
        "`slots` blank when there are zero slots, `[]`). Order matters less than accuracy; "
        "repeated slot types are allowed (e.g., `place_name=मुंबई | place_name=दिल्ली`).",
        "3. **Exact substring rule:** Every `value` after `=` must match exact characters "
        "inside `utt` (including Devanagari nukta/matra).",
        "4. **Hindi postpositions & time modifiers (stay consistent):**",
        "   - Keep clean entity spans **without** trailing case postpositions "
        "(`में`, `का`, `की`, `के`, `को`, `से`, `पर`) — e.g., in "
        '`"भारत में समय क्या है"`, write `place_name=भारत` rather than '
        "`place_name=भारत में`.",
        "   - Include time-of-day/unit words when they specify the clock time "
        "(`time=सुबह छह बजे`, `time=तीन बजे`).",
        "5. **Partial completion is fine:** Every row where `utt` is blank is automatically "
        "skipped during CSV validation, though aiming for **100–120 filled rows** "
        "(1–2 per intent across most scenarios) makes the contamination guard strong.",
        "",
        "---",
        "",
        f"## All {len(taxonomy.intent_to_scenario)} Intents (Grouped by Scenario)",
        "",
        "| Scenario | Intent | Common Slots in `train` |",
        "|---|---|---|",
    ]

    for scenario in sorted(by_scenario.keys()):
        for intent in sorted(by_scenario[scenario]):
            top = taxonomy.intent_top_slots.get(intent, [])
            slots_str = ", ".join(f"`{s}`" for s in top) if top else "*(usually none)*"
            lines.append(f"| `{scenario}` | `{intent}` | {slots_str} |")

    lines.extend(
        [
            "",
            "---",
            "",
            f"## All {len(taxonomy.valid_slot_types)} Valid Slot Types",
            "",
            "| Slot Type | Meaning / Examples |",
            "|---|---|",
        ]
    )

    for st in sorted(taxonomy.valid_slot_types):
        gloss = SLOT_GLOSSES.get(st, "Entity value extracted verbatim from utterance")
        lines.append(f"| `{st}` | {gloss} |")

    lines.append("")
    return "\n".join(lines)


def generate_a5_kit(
    *,
    splits_dir: Path,
    out_dir: Path,
    locale: str = "hi-IN",
    rows_per_intent: int = 2,
) -> dict[str, Any]:
    """Generate ``INTENT_SLOT_CHEATSHEET.md`` and an Excel-ready UTF-8-BOM CSV template."""
    if rows_per_intent < 1:
        raise ValueError(f"rows_per_intent must be >= 1, got {rows_per_intent}")

    taxonomy = extract_massive_taxonomy(splits_dir, locale=locale)
    out_dir.mkdir(parents=True, exist_ok=True)

    cheatsheet_path = out_dir / "INTENT_SLOT_CHEATSHEET.md"
    cheatsheet_path.write_text(_render_cheatsheet_markdown(taxonomy, locale), encoding="utf-8")

    locale_slug = locale.replace("-", "_")
    csv_path = out_dir / f"{locale_slug}_fresh_template.csv"

    ordered_intents = sorted(
        taxonomy.intent_to_scenario.keys(),
        key=lambda i: (taxonomy.intent_to_scenario[i], i),
    )

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "intent", "typical_slots_hint", "utt", "slots", "notes"])
        row_idx = 1
        for intent in ordered_intents:
            top = taxonomy.intent_top_slots.get(intent, [])
            hint = ", ".join(top) if top else "(none)"
            for _ in range(rows_per_intent):
                writer.writerow([f"fresh_{row_idx:03d}", intent, hint, "", "", ""])
                row_idx += 1

    return {
        "locale": locale,
        "num_intents": len(taxonomy.intent_to_scenario),
        "num_slot_types": len(taxonomy.valid_slot_types),
        "num_template_rows": len(ordered_intents) * rows_per_intent,
        "cheatsheet_path": str(cheatsheet_path),
        "csv_path": str(csv_path),
    }


def convert_and_validate_csv(
    *,
    csv_path: Path,
    out_jsonl: Path,
    splits_dir: Path,
    locale: str = "hi-IN",
) -> dict[str, Any]:
    """Validate filled CSV rows against MASSIVE taxonomy & zero-overlap rules, then write JSONL."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    taxonomy = extract_massive_taxonomy(splits_dir, locale=locale)

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_utts: set[str] = set()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"id", "intent", "utt", "slots"}
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"CSV must contain columns {sorted(required_cols)}, got {reader.fieldnames}"
            )

        for csv_line, raw_row in enumerate(reader, start=2):
            utt = str(raw_row.get("utt") or "").strip()
            if not utt:
                continue

            row_id = str(raw_row.get("id") or f"line_{csv_line}").strip() or f"line_{csv_line}"
            intent = str(raw_row.get("intent") or "").strip()
            raw_slots = str(raw_row.get("slots") or "")

            row_errors: list[str] = []
            if row_id in seen_ids:
                row_errors.append(f"duplicate id {row_id!r}")
            seen_ids.add(row_id)

            scenario = taxonomy.intent_to_scenario.get(intent)
            if scenario is None:
                row_errors.append(f"unknown intent {intent!r}")

            utt_norm = normalize_utt(utt)
            if utt_norm in taxonomy.existing_utts_norm:
                row_errors.append("utterance already exists in MASSIVE train/dev/test")
            if utt_norm in seen_utts:
                row_errors.append("duplicate utterance within fresh CSV")
            seen_utts.add(utt_norm)

            parsed_slots: list[list[str]] = []
            try:
                parsed_slots = parse_slots_spec(raw_slots)
            except ValueError as exc:
                row_errors.append(str(exc))

            for st, val in parsed_slots:
                if st not in taxonomy.valid_slot_types:
                    row_errors.append(f"unknown slot_type {st!r}")
                if val not in utt:
                    row_errors.append(f"slot value {val!r} is not an exact substring of utt")

            if row_errors:
                errors.append(f"[line {csv_line}, id={row_id}] " + "; ".join(row_errors))
                continue

            assert scenario is not None
            target_json = json.dumps({"intent": intent, "slots": parsed_slots}, ensure_ascii=False)
            records.append(
                {
                    "id": row_id,
                    "locale": locale,
                    "partition": "fresh_test",
                    "scenario": scenario,
                    "intent": intent,
                    "utt": utt,
                    "slots": parsed_slots,
                    "target_json": target_json,
                    "in_train_exact": False,
                }
            )

    if errors:
        raise ValueError(
            f"Found {len(errors)} validation error(s) in {csv_path}:\n" + "\n".join(errors)
        )
    if not records:
        raise ValueError(f"No filled utterances found in {csv_path}")

    write_jsonl(out_jsonl, records)

    slot_rows = sum(1 for r in records if r["slots"])
    dup_slot_rows = sum(
        1
        for r in records
        if len({st for st, _ in r["slots"]}) < len(r["slots"])
    )
    return {
        "locale": locale,
        "n_rows": len(records),
        "unique_intents": len({r["intent"] for r in records}),
        "rows_with_slots": slot_rows,
        "rows_without_slots": len(records) - slot_rows,
        "rows_with_duplicate_slot_type": dup_slot_rows,
        "out_jsonl": str(out_jsonl),
        "sha256": sha256_file(out_jsonl),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-kit", help="Generate A5 cheatsheet and blank CSV template")
    gen.add_argument("--splits-dir", type=Path, default=Path("data/processed/massive-1.1"))
    gen.add_argument("--out-dir", type=Path, default=Path("data/hand_labelled"))
    gen.add_argument("--locale", type=str, default="hi-IN")
    gen.add_argument("--rows-per-intent", type=int, default=2)

    val = sub.add_parser("validate-csv", help="Validate filled CSV and convert to JSONL")
    val.add_argument(
        "--csv",
        type=Path,
        default=Path("data/hand_labelled/hi_IN_fresh_template.csv"),
    )
    val.add_argument(
        "--out-jsonl",
        type=Path,
        default=Path("data/hand_labelled/hi_IN_fresh.jsonl"),
    )
    val.add_argument("--splits-dir", type=Path, default=Path("data/processed/massive-1.1"))
    val.add_argument("--locale", type=str, default="hi-IN")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "generate-kit":
        summary = generate_a5_kit(
            splits_dir=args.splits_dir,
            out_dir=args.out_dir,
            locale=args.locale,
            rows_per_intent=args.rows_per_intent,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    try:
        summary = convert_and_validate_csv(
            csv_path=args.csv,
            out_jsonl=args.out_jsonl,
            splits_dir=args.splits_dir,
            locale=args.locale,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Validation failed:\n{exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
