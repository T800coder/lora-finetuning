# Hindi Test Error Analysis (Requirement R8)

Hand-categorised error analysis of **60 Hindi (`hi-IN`) test mistakes** from the fine-tuned `meta-llama/Llama-3.2-3B` LoRA model (`r = 16`, `alpha = 32`, `bf16`, monolingual `hi-IN`), satisfying Requirement **R8** (`at least 50 test mistakes read and categorised by hand`).

The full 60-row annotated file is checked in at [`docs/error_analysis_hi.jsonl`](error_analysis_hi.jsonl).

---

## 1. Sample Provenance

- **Source run:** `runs/phase3/final_lora_r16_hi/hi-IN/test_predictions_seed42.jsonl`
- **Model & config:** `meta-llama/Llama-3.2-3B`, LoRA `r = 16`, `alpha = 32`, `epochs = 3`, `lr = 2e-4`, seed `42`
- **Full `seed42` `hi-IN` test outcomes (`n = 2,974`):**
  - Exact Match: **`66.85%`** (`1,988 / 2,974` correct)
  - Total Exact-Match errors: **`986`** (`0` JSON parse failures — `100.00%` JSON validity)
  - Full-test error breakdown across all `986` errors:
    - `slots_only`: `644 / 986` (`65.3%`)
    - `intent_only`: `201 / 986` (`20.4%`)
    - `both_intent_and_slots`: `141 / 986` (`14.3%`)
    - `invalid_json`: `0 / 986` (`0.0%`)
- **Hand-read sample:** The first `60` exact-match errors in test-file order (a deterministic sample, not a random one) in [`runs/phase4/error_analysis_hi.jsonl`](../runs/phase4/error_analysis_hi.jsonl) / [`docs/error_analysis_hi.jsonl`](error_analysis_hi.jsonl).

---

## 2. Coarse Breakdown (`n = 60` Sample)

| Coarse Error Type | Count | Share (`n = 60`) | Full `seed42` Share (`n = 986`) | Meaning |
|---|---:|---:|---:|---|
| `slots_only` | 41 | 68.3% | 65.3% (`644`) | Intent exact; slot multiset mismatch |
| `intent_only` | 13 | 21.7% | 20.4% (`201`) | Slot multiset exact (often `[]`); wrong intent |
| `both_intent_and_slots` | 6 | 10.0% | 14.3% (`141`) | Both intent and slot multiset wrong |
| `invalid_json` | 0 | 0.0% | 0.0% (`0`) | Malformed JSON or wrong top-level schema |

The LoRA model makes **zero structural JSON errors** across the entire `2,974`-example Hindi test set. Over two-thirds of remaining errors are pure slot-extraction mismatches when the intent is already right.

---

## 3. Fine-Grained Error Taxonomy (`n = 60` Hand-Categorised)

| Category | Count | Share | What Happens |
|---|---:|---:|---|
| `slot_boundary_postposition_or_modifier` | 14 | 23.3% | Core entity and slot type match, but span differs on a Hindi postposition (`में`, `का`, `की`, `के बाद`), time unit (`बजे`), time-of-day prefix (`सुबह`, `दिन के`), or qualifier (`एक`, `एक्सप्रेस`, `निकालने`). |
| `slot_missing_or_spurious` | 12 | 20.0% | Intent is right, but the model dropped a real slot (`1072`, `8916`, `11536`, `15138`) or emitted an extra slot absent in gold (`3714`, `4248`, `6325`, `8035`, `13077`). |
| `slot_type_confusion_or_granularity` | 11 | 18.3% | Intent is right and spans overlap, but slot type differs (`time` vs `date`, `food_type` vs `ingredient`, `business_name` vs `media_type`) or compound spans are split/merged differently (`जय और वीरू`, `कार का भुगतान`, `सुबह दस बजे`). |
| `gold_annotation_noise_or_translation` | 9 | 15.0% | Crowd-translated MASSIVE `hi-IN` gold label is demonstrably wrong or truncated, and the model prediction is cleaner or more faithful (`दिल्ली` as `place_name`, `अरिजीत सिंह` as `artist_name`, `नया ट्वीट खोजो` as `social_query`). |
| `intent_confusion_close_or_ambiguous` | 7 | 11.7% | Genuine semantic overlap between closely related intents (`transport_query` vs `transport_traffic`, `calendar_query` vs `calendar_set`, `email_addcontact` vs `email_query`, `general_quirky` vs `qa_factoid`). |
| `underspecified_or_noisy_utterance` | 7 | 11.7% | 1–3 word fragment, bare proper noun (`न्यूयॉर्क`, `कुंग फू पांडा तीन`), or awkward literal machine translation (`मतदान` = voting for "polling") without enough context to disambiguate. |
| **Total** | **60** | **100.0%** | |

---

## 4. Concrete Examples from the 60 Rows

### A. Hindi Postposition & Modifier Boundary Mismatches (`14 / 60`, `23.3%`)

Gold spans in MASSIVE `hi-IN` are inconsistent about attaching Hindi postpositions and time modifiers (likely an artefact of English-to-Hindi projection during dataset creation). Under strict string Exact Match, even a single trailing postposition causes a full failure:

- **`id=5427`** — `"भारत में इस समय क्या समय है"` (*"What time is it in India right now?"*)
  - Gold: `{"intent": "datetime_query", "slots": [["place_name", "भारत में"]]}`
  - Pred: `{"intent": "datetime_query", "slots": [["place_name", "भारत"]]}`
  - Note: Gold attached the locative postposition `में` (*"in"*); the model extracted the cleaner noun phrase `भारत`.
- **`id=16907`** (same pattern in **`17095`**) — `"राम का फ़ोन नंबर दो"` (*"Give Ram's phone number"*)
  - Gold: `{"intent": "email_querycontact", "slots": [["person", "राम का"], ["personal_info", "फ़ोन नंबर"]]}`
  - Pred: `{"intent": "email_querycontact", "slots": [["person", "राम"], ["personal_info", "फ़ोन नंबर"]]}`
  - Note: Gold attached the genitive marker `का` (*"'s"*); the model extracted the person name `राम`.
- **`id=4443`** (same pattern in **`7666`**) — `"कॉफ़ी मशीन को तीन बजे स्टार्ट कर दो"` (*"Start the coffee machine at 3 o'clock"*)
  - Gold: `{"intent": "iot_coffee", "slots": [["device_type", "कॉफ़ी मशीन"], ["time", "तीन"]]}`
  - Pred: `{"intent": "iot_coffee", "slots": [["device_type", "कॉफ़ी मशीन"], ["time", "तीन बजे"]]}`
  - Note: Gold excluded the Hindi clock unit `बजे` (*"o'clock"*); the model included it.
- **`id=939`** (same pattern in **`6761`**, **`7039`**) — `"सुबह सात बजे के लिए मेरा अलार्म लगाओ"` (*"Set my alarm for 7 am"*)
  - Gold: `{"intent": "alarm_set", "slots": [["time", "सुबह सात बजे"]]}`
  - Pred: `{"intent": "alarm_set", "slots": [["time", "सात बजे"]]}`
  - Note: Here the model dropped the leading time-of-day qualifier `सुबह` (*"morning"*), losing the AM/PM disambiguation.

### B. Crowd-Translation & Gold Annotation Noise (`9 / 60`, `15.0%`)

In 9 of 60 errors (`15.0%`), inspection shows the MASSIVE `hi-IN` gold annotation itself is broken or misaligned, while the fine-tuned model often recovers the sensible interpretation:

- **`id=12526`** — `"दिल्ली जाने का सबसे तेज़ तरीका कौन सा है"` (*"What is the fastest way to get to Delhi?"*)
  - Gold: `{"intent": "transport_query", "slots": [["business_name", "दिल्ली"]]}`
  - Pred: `{"intent": "transport_query", "slots": [["place_name", "दिल्ली"]]}`
  - Note: Gold mislabels the city Delhi as `business_name`; the model is semantically right (`place_name`).
- **`id=5158`** — `"please अरिजीत सिंह album से latest गाना चलाओ"` (*"Please play the latest song from the Arijit Singh album"*)
  - Gold: `{"intent": "play_music", "slots": [["music_album", "अरिजीत सिंह"]]}`
  - Pred: `{"intent": "play_music", "slots": [["artist_name", "अरिजीत सिंह"]]}`
  - Note: Gold labels Arijit Singh as `music_album`; the model correctly predicts `artist_name`.
- **`id=3539`** — `"कृपया मोहम्मद रफ़ी के द्वारा कुछ-कुछ होता है चालू करें"` (*"Please play Kuch Kuch Hota Hai by Mohammed Rafi"*)
  - Gold: `{"intent": "play_music", "slots": [["artist_name", "मोहम्मद रफ़ी"], ["song_name", "कुछ-कुछ"]]}`
  - Pred: `{"intent": "play_music", "slots": [["artist_name", "मोहम्मद रफ़ी"], ["song_name", "कुछ-कुछ होता है"]]}`
  - Note: Gold truncated the title to `कुछ-कुछ`; the model predicted the complete title.
- **`id=17107`** — `"नया ट्वीट खोजो"` (*"Search for a new tweet"*)
  - Gold: `{"intent": "email_query", "slots": []}`
  - Pred: `{"intent": "social_query", "slots": [["media_type", "ट्वीट"]]}`
  - Note: Gold mislabels searching a tweet as `email_query`.
- **`id=1042`** — `"कृपया folder app खोलें"` (*"Please open folder app"*): Gold `takeaway_order` vs Pred `lists_createoradd`.
- **`id=10097`** — `"मैं एक चीज़बर्गर पसंद करूँगा"` (*"I would like a cheeseburger"*): Gold `cooking_recipe` vs Pred `takeaway_order`.

### C. Missing or Spurious Slots (`12 / 60`, `20.0%`)

- **`id=1072`** — `"कृपया स्क्रीन की चमक को पूरी तरह बढ़ा दें"` (*"Please increase screen brightness completely"*)
  - Gold: `iot_hue_lightup`, `[["device_type", "स्क्रीन"], ["change_amount", "पूरी"]]`
  - Pred: `iot_hue_lightup`, `[]` (missed both slots despite correct intent).
- **`id=3714`** — `"मेरी डार्क प्लेलिस्ट को चालू करो"` (*"Start my Dark playlist"*)
  - Gold: `play_music`, `[]` vs Pred: `play_music`, `[["playlist_name", "डार्क प्लेलिस्ट"]]` (model extracted an entity that MASSIVE left unlabelled; similarly `id=8035` `"ऑइल change"`, `id=13077` `"जन्मदिन"`).

### D. Slot Type Confusion or Compound Split/Merge Granularity (`11 / 60`, `18.3%`)

- **`id=8568`** — `"...जय और वीरू को..."` (*"...to Jay and Veeru..."*)
  - Gold: `[["person", "जय और वीरू"]]` vs Pred: `[["person", "जय"], ["person", "वीरू"]]` (splitting conjoined entities into two `person` slots vs keeping one compound span).
- **`id=7098`** — `"...मेरी कार का भुगतान जोड़ें"` (*"...add my car payment"*)
  - Gold: `[["event_name", "कार"], ["event_name", "भुगतान"]]` vs Pred: `[["event_name", "कार का भुगतान"]]` (gold over-split the noun phrase; model kept the unified phrase).
- **`id=10182`** — `"मुझे आमलेट बनाने के लिए कितने अंडे की जरूरत है"` (*"How many eggs do I need to make an omelette?"*)
  - Gold: `[["food_type", "आमलेट"], ["food_type", "अंडे"]]` vs Pred: `[["food_type", "आमलेट"], ["ingredient", "अंडे"]]` (`ingredient` vs `food_type` ontology overlap).
- **`id=11744`** — `"इस सप्ताह के अंत में..."`: Gold `time` vs Pred `date` (`time`/`date` taxonomy boundary).

### E. Close or Ambiguous Intent Confusion (`7 / 60`, `11.7%`)

- **`id=12759`** — `"दिल्ली के लिए ड्राइविंग टाइम क्या है"` (*"What is the driving time to Delhi?"*): Gold `transport_query` vs Pred `transport_traffic` (closely overlapping travel/traffic intents).
- **`id=11180`** — `"मेरी पार्टी की योजना"` (*"My party plan"*): Gold `calendar_query` vs Pred `calendar_set`.
- **`id=13340`**, **`id=14791`** — boundary between `qa_factoid` and the catch-all `general_quirky`.

### F. Underspecified or Literal-MT Utterances (`7 / 60`, `11.7%`)

- **`id=12264`** — `"न्यूयॉर्क"` (*"New York"*): single proper noun with zero verb; Gold `transport_query` vs Pred `qa_factoid`.
- **`id=12104`** — `"कुंग फू पांडा तीन"` (*"Kung Fu Panda 3"*): Gold `recommendation_movies` vs Pred `play_game`.
- **`id=16275`** — `"नए ईमेल के लिए मतदान आरंभ करें"` (*literally "Start electoral voting for new email"*): literal machine translation rendered *"polling (checking) for new email"* as `मतदान` (*voting*), confusing the model (`email_sendemail` vs `email_query`).

---

## 5. Main Takeaways

1. **Structural mastery is solved:** Fine-tuned `Llama-3.2-3B` achieves `100.00%` JSON schema validity (`0 / 2,974` parse failures). The remaining `33.15%` gap to `100%` EM on `seed42` is semantic/annotation, not formatting.
2. **Hindi-specific error sources (`hi-IN` trails `en-US` by `7.63` points, `66.70%` vs `74.33%`):** `38.3%` (`23 / 60`) of the sampled Hindi mistakes are either postposition/modifier boundary conventions (`23.3%`, such as `भारत` vs `भारत में` or `तीन` vs `तीन बजे`) or crowd-translation/gold-label errors (`15.0%`), plus `11.7%` literal-MT or fragment utterances (`मतदान` for "polling", bare proper nouns). These are plausible contributors to the gap, but no English sample was hand-read, so how much of the 7.63 points they explain is not measured.
3. **Practical implication:** If deployed downstream, normalising trailing Hindi case postpositions (`का`, `की`, `के`, `में`, `पर`) and reporting relaxed span overlap alongside strict Exact Match would reflect true extraction quality more fairly—and motivates building a clean, natively written Hindi contamination-guard evaluation set (Decision **A5**).
