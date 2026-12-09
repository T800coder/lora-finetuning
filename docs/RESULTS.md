# Experimental Results & Findings

All numbers in this document are verified directly from saved run files under `runs/` and `data/processed/massive-1.1/splits_manifest.json` (Requirement **R9**). Every GPU measurement ran on a single **NVIDIA L40S (44.4 GiB)** node on IIT Bombay's Prajna cluster; classical baselines ran on CPU.

---

## 1. Answer to the Central Research Question

> *When does fine-tuning a small open language model with LoRA/QLoRA for Hindi-English intent classification and slot extraction beat cheaper options (classical TF-IDF/linear, zero/few-shot prompting, fine-tuned multilingual encoder) and a larger local open model (`Qwen3-8B` 4-bit), once accuracy, measured cost, and latency are all counted?*

| Regime | Best Choice (Measured) | Why It Wins Here |
|---|---|---|
| **Maximum Hindi Accuracy or Scarce Data (`1%`–`10%` labels / `115`–`1,151` rows)** | **LoRA `r=16` (`meta-llama/Llama-3.2-3B`, bilingual `hi+en`)** | Beats `XLM-R-base` by **+3.83 EM** on full `hi-IN` (`67.33%` vs `63.50%`), beats `100%`-data Classical TF-IDF+SGD using only **`10%` of training data** (`53.72%` vs `49.58%`), and beats 4-bit `Qwen3-8B` 8-shot by **+49.03 EM** while running **`10.5×` faster** (`23.6 s/1k` vs `247.1 s/1k`). |
| **Memory-Constrained GPU Training (`< 6 GiB` VRAM)** | **4-bit NF4 QLoRA `r=16` (`Llama-3.2-3B`)** | Cuts Hindi training peak VRAM by **2.16 GiB** (`5.71 GiB` vs `7.87 GiB`) for only **−0.41 EM** on `hi-IN` (`66.29%` vs `66.70%`), at the cost of **`1.49×` slower inference** (`35.4 s/1k` vs `23.8 s/1k`) due to on-the-fly 4-bit dequantisation. Evaluation at batch size `64` still peaked at `8.45 GiB`, so the under-6-GiB figure is for training only. |
| **Latency-Critical / Low-VRAM Production Serving (`100%` labelled data)** | **Fine-tuned `FacebookAI/xlm-roberta-base`** | Delivers **`94%`–`95%` of LoRA's Exact Match** (`63.50%` vs `67.33%` `hi-IN`; `70.78%` vs `74.33%` `en-US`) at **`177×` lower latency** (`133.4 ms/1k` vs `23,558.8 ms/1k`) and **`4.29 GiB` VRAM**, when full `11.5k` training labels are available. Fails catastrophically at `1%` data (`2.17%` EM). |
| **Zero-GPU / Sub-Second Prototyping** | **Classical TF-IDF + SGD** | Trains in **`2.9 s`** on CPU, serves at **`62.8 ms/1k`** (`15,933 ex/s`), and reaches `49.58%` `hi-IN` EM—making it **`2.7×` better** than 8-shot `Qwen3-8B` (`18.30%`) at negligible compute cost. |
| **Zero-Shot / Few-Shot Prompting (Even `Qwen3-8B`)** | **Avoid for strict 60-intent / 55-slot schemas** | Zero-shot `Llama-3.2-3B` scores `0.20%` `hi-IN` EM; 8-shot reaches `17.10%`; even 4-bit `Qwen3-8B` 8-shot only reaches `18.30%` EM while consuming `14.52 GiB` VRAM and `247.1 s/1k`. |

---

## 2. Phase 0: Dataset Properties & Base Model Selection

### Dataset Inspection (`A3`, `A4`)
- **Dataset:** Amazon MASSIVE 1.1 (`hi-IN` + `en-US`, CC BY 4.0, 60 intents, 55 slot types, `11,514` train / `2,033` dev / `2,974` test per locale).
- **Combined Split Manifest SHA-256:** `374ca4485055a09d675f9e1db7e2ce3d6063d40b42486a9d0d5a9700980a20ad`
- **Repeated slot types (`A3` schema decision):** `533 / 16,521` rows (`3.23%`) in `hi-IN` (`374` train / `72` dev / `87` test) and `505 / 16,521` rows (`3.06%`) in `en-US` contain repeated slot types (such as two `place_name` or two `food_type` values). This forced the ordered list-of-pairs schema `{"intent": "...", "slots": [["slot_type", "value"], ...]}` over a flat JSON `dict`.
- **Train/Test Exact Utterance Overlap:** `133` rows in `hi-IN` test (`2,841` unseen) and `21` rows in `en-US` test (`2,953` unseen). Both Full Test and Dedup Unseen Test are reported for every method.

### Phase 0 Candidate Probe (`B1`, SLURM Job `422347`, All `2,033` `dev` Rows)

| Base Model | Status | `hi-IN` tok/utt (max SFT seq) | `en-US` tok/utt (max SFT seq) | `hi/en` Ratio | bf16 Peak VRAM | 4-bit QLoRA Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-1.7B-Base` | `ok` | 32.085 (187) | 7.405 (92) | 4.33× | 5.695 GiB | 4.952 GiB |
| `Qwen/Qwen3-4B-Base` | `ok` | 32.085 (187) | 7.405 (92) | 4.33× | 11.692 GiB | 8.584 GiB |
| `meta-llama/Llama-3.2-1B` | `ok` | 18.949 (129) | 7.403 (93) | 2.56× | 3.620 GiB | 3.104 GiB |
| **`meta-llama/Llama-3.2-3B` (Selected)** | `ok` | **18.949 (129)** | **7.403 (93)** | **2.56×** | **8.301 GiB** | **5.785 GiB** |
| `google/gemma-3-1b-pt` | `blocked_load_error` (`403` gated) | — | — | — | — | — |

**Selection rationale:** `Llama-3.2-3B` tokenizes Hindi in `18.9` tokens/utterance (`2.56×` English) versus `32.1` tokens/utterance (`4.33×` English) for Qwen3, cutting Hindi sequence length by `41%` while fitting comfortably in `8.30 GiB` (bf16) and `5.79 GiB` (4-bit QLoRA).

---

## 3. Main Test Results (Held-Out `test`, `n = 2,974`)

All final rows report **mean ± std over 5 seeds (`42–46`)**, except `Llama-3.2-3B` 0-shot greedy (`1` deterministic seed). Prompting rows use a header that lists all 60 valid intents but not the 55 slot types (see `src/lora_ft/baselines/prompting.py`); slot names are visible only through the `k` demonstrations, so prompting slot F1 and EM are a lower bound for what a schema-complete prompt could reach. Latency is measured end-to-end on the test split after GPU warmup.

### 3.1 Hindi (`hi-IN` — Headline Locale, `2,841` Dedup Unseen)

| Method / Config | Train Locale(s) | EM (Full) | EM (Unseen) | Intent Acc | Slot F1 | JSON Valid | Latency `ms/1k` (HW) | Eval VRAM | Train Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Llama-3.2-3B` LoRA `r=16` (`bf16`)** | `hi-IN + en-US` | **67.33 ± 0.27%** | **66.45 ± 0.28%** | **88.48 ± 0.23%** | **75.67 ± 0.32%** | 100.00% | 23,558.8 (GPU) | 9.53 GiB | 1,531.8 s |
| `Llama-3.2-3B` LoRA `r=16` (`bf16`) | `hi-IN` | 66.70 ± 0.31% | 65.85 ± 0.34% | 88.40 ± 0.34% | 75.40 ± 0.17% | 100.00% | 23,802.4 (GPU) | 9.53 GiB | 801.5 s |
| `Llama-3.2-3B` 4-bit QLoRA `r=16` | `hi-IN` | 66.29 ± 0.41% | 65.41 ± 0.43% | 88.22 ± 0.33% | 75.10 ± 0.28% | 100.00% | 35,445.2 (GPU) | 8.45 GiB | 1,183.9 s |
| `XLM-R-base` (`lr=5e-5`, 8 ep) | `hi-IN` | 63.50 ± 0.19% | 62.48 ± 0.21% | 86.68 ± 0.33% | 71.91 ± 0.28% | 100.00% | **133.4 (GPU)** | **4.29 GiB** | — |
| `Classical TF-IDF + SGD` (`alpha=1e-5`) | `hi-IN` | 49.58 ± 0.99% | 48.16 ± 0.99% | 81.30 ± 0.18% | 58.89 ± 1.58% | 100.00% | **62.8 (CPU)** | CPU | **2.9 s** |
| `MuRIL-base-cased` (`lr=5e-5`, 8 ep)* | `hi-IN` | 26.05 ± 2.07% | 25.44 ± 1.93% | 76.58 ± 2.52% | 18.99 ± 5.18% | 100.00% | 127.9 (GPU) | 3.67 GiB | — |
| `Qwen/Qwen3-8B` 4-bit 8-shot | `hi-IN` prompts | 18.30 ± 1.96% | 17.37 ± 1.86% | 67.35 ± 1.10% | 15.89 ± 2.08% | 99.74% | 247,115.8 (GPU) | 14.52 GiB | — |
| `Llama-3.2-3B` `bf16` 8-shot | `hi-IN` prompts | 17.10 ± 2.03% | 16.26 ± 1.98% | 57.38 ± 1.60% | 13.32 ± 2.97% | 99.28% | 78,767.8 (GPU) | 10.81 GiB | — |
| `Llama-3.2-3B` `bf16` 0-shot (1 run) | — | 0.20% | 0.11% | 37.76% | 0.44% | 78.35% | 54,536.6 (GPU) | 11.44 GiB | — |

*\*Diagnostic note on `MuRIL-base-cased`:* Under the shared encoder LR grid (`{2e-5, 3e-5, 5e-5}` for 8 epochs), `MuRIL` produced `0.00%` Slot Micro-F1 at `2e-5` and `3e-5` on `dev`, only beginning to fit the randomly initialized BIO token classification head at `5e-5` (`21.50%` dev Slot F1, `18.99%` test Slot F1). We report it honestly as measured without post-hoc tuning; improving `MuRIL` would require a higher head learning rate or longer schedule.

### 3.2 English (`en-US` — Parallel Comparison, `2,953` Dedup Unseen)

| Method / Config | Train Locale(s) | EM (Full) | EM (Unseen) | Intent Acc | Slot F1 | JSON Valid | Latency `ms/1k` (HW) | Eval VRAM | Train Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Llama-3.2-3B` LoRA `r=16` (`bf16`)** | `en-US` | **74.33 ± 0.11%** | **74.20 ± 0.10%** | 90.45 ± 0.14% | **83.06 ± 0.13%** | 100.00% | 17,603.6 (GPU) | 7.50 GiB | 731.0 s |
| `Llama-3.2-3B` LoRA `r=16` (`bf16`) | `hi-IN + en-US` | 74.28 ± 0.30% | 74.16 ± 0.32% | 90.57 ± 0.24% | 83.01 ± 0.27% | 99.99% | 17,840.9 (GPU) | 7.50 GiB | 1,531.8 s |
| `Llama-3.2-3B` 4-bit QLoRA `r=16` | `en-US` | 74.08 ± 0.57% | 73.95 ± 0.56% | **90.63 ± 0.10%** | 82.87 ± 0.39% | 100.00% | 26,262.5 (GPU) | 5.12 GiB | 1,031.5 s |
| `XLM-R-base` (`lr=5e-5`, 8 ep) | `en-US` | 70.78 ± 0.25% | 70.65 ± 0.26% | 89.47 ± 0.09% | 79.11 ± 0.65% | 100.00% | **122.0 (GPU)** | **4.26 GiB** | — |
| `Classical TF-IDF + SGD` (`alpha=1e-5`) | `en-US` | 54.16 ± 1.38% | 53.97 ± 1.38% | 84.80 ± 0.19% | 61.72 ± 2.06% | 100.00% | **73.0 (CPU)** | CPU | **2.7 s** |
| `Qwen/Qwen3-8B` 4-bit 8-shot | `en-US` prompts | 20.81 ± 2.34% | 20.69 ± 2.35% | 74.18 ± 0.69% | 19.84 ± 2.26% | 99.93% | 173,686.3 (GPU) | 12.64 GiB | — |
| `Llama-3.2-3B` `bf16` 8-shot | `en-US` prompts | 18.68 ± 1.84% | 18.56 ± 1.86% | 62.47 ± 1.10% | 16.70 ± 4.23% | 99.67% | 56,715.0 (GPU) | 9.45 GiB | — |
| `Llama-3.2-3B` `bf16` 0-shot (1 run) | — | 0.87% | 0.81% | 42.54% | 3.05% | 78.65% | 51,830.1 (GPU) | 9.90 GiB | — |

---

## 4. Controlled Ablations (`B3`: Rank & Training Language)

### 4.1 LoRA Rank Sweep on `hi-IN` `dev` (`n = 2,033`, 3 Seeds `42–44`, Selected on `dev` Only)

All sweeps adapt all 7 linear projections per Transformer layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with `lora_alpha = 2 * r`, `lr = 2e-4`, `3` epochs, `batch_size = 4`, `grad_accum = 4` (effective batch `16`).

| Rank `r` (`alpha`) | Trainable Params | Share of Total (Base + Adapter) | `dev` EM | `dev` Intent Acc | `dev` Slot F1 | Train Peak VRAM | Mean Train Time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `r = 4` (`8`) | 6,078,464 | 0.1888% | 65.29 ± 0.10% | 87.80 ± 0.61% | 74.90 ± 0.34% | 7.661 GiB | 1,008.0 s |
| `r = 8` (`16`) | 12,156,928 | 0.3770% | 66.19 ± 0.45% | 88.42 ± 0.52% | 75.32 ± 0.36% | 7.724 GiB | 1,004.9 s |
| **`r = 16` (`32`)** | **24,313,856** | **0.7511%** | **66.72 ± 0.44%** | **88.51 ± 0.22%** | **76.00 ± 0.44%** | 7.863 GiB | 971.8 s |
| `r = 32` (`64`) | 48,627,712 | 1.4910% | 66.13 ± 0.19% | 88.23 ± 0.19% | 75.75 ± 0.48% | 8.144 GiB | 868.0 s |

**Finding:** `dev` Exact Match rises from `r = 4` to a peak at **`r = 16` (`0.7511%` trainable parameters)**: moving `4 -> 8 -> 16` gains `+1.43 EM`, and `r = 32` (`48.6M` params) is `-0.59 EM` lower. With 3 seeds the standard error of the `r = 8` vs `r = 16` difference is about `0.36 pp`, so `r = 8`, `16` and `32` are not clearly separated; only `r = 4` is clearly worse. `r = 16` was chosen as the highest mean on `dev`. The `r = 32` dip may be mild overfitting at the fixed `2e-4` learning rate, but this was not tested.

### 4.2 Training Language & Cross-Lingual Transfer (`r = 16`, 3-Seed `dev` & 5-Seed `test`)

| Train Locale(s) | Eval Locale | `dev` EM (3 seeds) | `test` EM (5 seeds) | Takeaway |
|---|---|---:|---:|---|
| `hi-IN` (`11,514` rows) | `hi-IN` | 66.72 ± 0.44% | 66.70 ± 0.31% | Strong monolingual baseline |
| `en-US` (`11,514` rows) | `en-US` | 74.09 ± 0.39% | **74.33 ± 0.11%** | Clean English ceiling (`+7.63` vs `hi-IN`) |
| `en-US` (`11,514` rows) | `hi-IN` (**0-shot transfer**) | **51.45 ± 0.39%** | — *(dev only)* | Above the `100%`-data Hindi classical baseline (`49.58%`) & 8-shot `Qwen3-8B` (`18.30%`) without a single Hindi label (note: this is a `dev` number and the comparison points are `test` numbers) |
| **`hi-IN + en-US` (`23,028` rows)** | `hi-IN` | **67.06 ± 0.42%** | **67.33 ± 0.27%** | **+0.63 EM** gain on Hindi test without hurting English (`74.28%` vs `74.33%`) |

---

## 5. QLoRA (4-bit NF4) vs. LoRA (`bf16`) (`B2`, `r = 16`, 5 Seeds)

| Comparison | `bf16` LoRA | 4-bit NF4 QLoRA | Delta (QLoRA − LoRA) |
|---|---:|---:|---:|
| **`hi-IN` Test EM** | 66.70 ± 0.31% | 66.29 ± 0.41% | **−0.41 pp** |
| **`en-US` Test EM** | 74.33 ± 0.11% | 74.08 ± 0.57% | **−0.25 pp** |
| **`hi-IN` Train Peak VRAM** | 7.871 GiB | **5.709 GiB** | **−2.162 GiB (−27.5%)** |
| **`en-US` Train Peak VRAM** | 7.086 GiB | **4.548 GiB** | **−2.538 GiB (−35.8%)** |
| **`hi-IN` Train Time (3 epochs)** | 801.5 s | 1,183.9 s | **1.48× slower** |
| **`hi-IN` Test Latency (`ms/1k`)** | 23,802.4 ms | 35,445.2 ms | **1.49× slower** |

**Finding:** Double-quantised 4-bit NF4 QLoRA preserves over `99%` of bf16 Exact Match (`-0.25` to `-0.41 pp`) and drops training peak memory under `6 GiB` (evaluation at batch size `64` peaked at `8.45 GiB`; smaller-GPU runs were not measured), while trading `~1.48×` longer training and inference time when adapters are left unmerged on top of 4-bit weights.

---

## 6. Data-Efficiency Curve (`D4`: `1%`, `10%`, `100%` of `hi-IN` Train, 5 Seeds)

Both `train_1pct` (`115` rows) and `train_10pct` (`1,151` rows) are stratified so all 60 intents appear at least once.

| Train Fraction (`n`) | `Llama-3.2-3B` LoRA `r=16` EM | `XLM-R-base` EM | LoRA Advantage |
|---|---:|---:|---:|
| **`1%` (`115` rows)** | **24.29 ± 1.17%** (`61.82%` Int, `39.26%` F1) | 2.17 ± 1.16% (`7.23%` Int, `0.00%` F1) | **+22.12 pp** (`XLM-R` collapses with ~2 ex/class) |
| **`10%` (`1,151` rows)** | **53.72 ± 0.55%** (`81.35%` Int, `64.73%` F1) | 38.66 ± 3.23% (`74.84%` Int, `46.17%` F1) | **+15.06 pp** (10%-data LoRA beats `100%`-data Classical `49.58%`) |
| **`100%` (`11,514` rows)** | **66.70 ± 0.31%** (`88.40%` Int, `75.40%` F1) | 63.50 ± 0.19% (`86.68%` Int, `71.91%` F1) | **+3.20 pp** (`+3.83 pp` with bilingual `67.33%`) |

**Takeaway:** Low-data efficiency is where generative LoRA completely dominates encoder BIO tagging. An encoder must train a brand-new 60-way intent head plus 111-way BIO slot head from random weights (`XLM-R` stays at `0.00%` Slot F1 at `1%` data), whereas `Llama-3.2-3B` reuses its pretrained semantic and JSON prior from day one.

---

## 7. Decision A5: Fresh Hand-Labelled Hindi Contamination-Guard Evaluation (`n = 61`, All `60` Intents)

To guard against potential pretraining memorisation of public Amazon MASSIVE 1.1 test utterances, all methods were evaluated on **61 native-Hindi utterances written for this project** (`data/hand_labelled/hi_IN_fresh.jsonl`, `sha256: 7f7b31755791ef52ccbcd94119326885d8c427485d9fa21e7186ba5408096074`, covering all `60` MASSIVE intents, `48` with slots and `11` with repeated slot types) authored and reviewed by Ishitva Yadav. No utterance matches MASSIVE as an exact string, but all 61 end in punctuation (MASSIVE utterances almost never do) and the overlap check only normalised case and whitespace. Once trailing punctuation is removed, **4 of 61 match a MASSIVE utterance**: `fresh_037` (train `4805`), `fresh_051` (train `3042`), `fresh_069` (test `3030`) and `fresh_075` (train `4639`). The other 57 have no match even after that normalisation. GPU scoring ran on Prajna `cn41-l40` (SLURM Job `427269`, `00:26:55`, `COMPLETED 0:0`).

| Run | Method | Model | Seeds | EM | Intent Acc | Slot F1 | JSON Valid | Latency `ms/1k` (HW) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`lora_r16_hi_seed42`** | `lora_bf16_r16` | `meta-llama/Llama-3.2-3B` | 1 | **60.66%** | **91.80%** | **79.31%** | 100.00% | 50,131.4 (GPU) |
| `lora_r16_bilingual_seed42` | `lora_bf16_r16` | `meta-llama/Llama-3.2-3B` | 1 | 57.38% | 90.16% | 76.84% | 100.00% | 52,707.4 (GPU) |
| `qlora_r16_hi_seed42` | `qlora_4bit_r16` | `meta-llama/Llama-3.2-3B` | 1 | 55.74% | **91.80%** | 76.47% | 100.00% | 69,010.0 (GPU) |
| `xlmr_base` | `multilingual_encoder` | `FacebookAI/xlm-roberta-base` | 5 | 49.18 ± 3.84% | 87.54 ± 1.87% | 67.79 ± 4.10% | 100.00% | **157.2 (GPU)** |
| `classical_tfidf_sgd` | `classical_tfidf_sgd` | `classical_tfidf_sgd` | 5 | 28.20 ± 0.73% | 75.08 ± 0.73% | 55.26 ± 2.18% | 100.00% | **295.6 (CPU)** |
| `llama32_3b_8shot` | `bf16_8shot` | `meta-llama/Llama-3.2-3B` | 5 | 21.31 ± 4.18% | 75.74 ± 2.14% | 14.05 ± 3.80% | 99.34% | 110,239.7 (GPU) |
| `qwen3_8b_4bit_8shot` | `qlora4bit_8shot` | `Qwen/Qwen3-8B` | 5 | 18.36 ± 4.69% | 85.25 ± 3.67% | 16.49 ± 3.44% | 100.00% | 403,969.5 (GPU) |
| `llama32_3b_zeroshot` | `bf16_0shot` | `meta-llama/Llama-3.2-3B` | 1 | 0.00% | 52.46% | 0.00% | 86.89% | 104,605.8 (GPU) |

**Findings:**
**How to read these numbers:** `n = 61`, so one utterance is `1.64 pp`. 95% Wilson intervals: `60.66%` EM (`37 / 61`) is `48.1%`–`71.9%`; `91.80%` intent accuracy (`56 / 61`) is `82.2%`–`96.4%`; `49.18%` (`30 / 61`) is `37.1%`–`61.4%`. The LoRA and QLoRA rows are one seed (42), unlike requirement R4; the other rows are 5-seed means. Adapters were decoded at batch size `8` here versus `64` on MASSIVE, so latencies are not comparable across the two tables.

1. **No sign that the MASSIVE score is inflated by memorisation:** On user-written Hindi, the Hindi-only adapter (`lora_r16_hi_seed42`) keeps **91.80%** intent accuracy (`56 / 61`) and **79.31%** Slot Micro-F1, while Exact Match falls from `66.85%` (same seed-42 checkpoint on MASSIVE test, see `ERROR_ANALYSIS.md`) to `60.66%`. That is consistent with genuine task learning rather than memorisation, but with 61 utterances and one seed it cannot rule contamination out, and the fresh set differs from MASSIVE in other ways (one utterance per intent, terminal punctuation, a single author).
2. **Realistic code-switching & modern Indian entities widen LoRA's lead over baselines:** Natural utterances containing real-world entities (`Swiggy`, `Uber`, `Blinding Lights`, `NVIDIA`, `वंदे भारत`) cause Classical TF-IDF+SGD to drop **−21.38 pp** (`49.58% -> 28.20%` EM) and `XLM-R-base` to drop **−14.32 pp** (`63.50% -> 49.18%` EM), while the seed-42 Hindi-only LoRA drops **−6.19 pp** (`66.85% -> 60.66%` EM; `−6.04 pp` if measured from the 5-seed mean `66.70%`). LoRA's lead over `XLM-R-base` goes from `+3.20 pp` on MASSIVE to **`+11.48 pp`** (`60.66%` vs `49.18%`, about 7 utterances). The direction is consistent across both EM and Slot F1, but the size is uncertain at `n = 61` with a single LoRA seed. Only `10 / 61` utterances contain English-script words, so this is mostly a test of natural Hindi phrasing rather than heavy code-switching. Note that the bilingual adapter, the best model on MASSIVE, scores `57.38%` here, 2 utterances below the Hindi-only adapter.

---

## 8. Reproducibility Environment (`R7`)

- **Compute Node:** IIT Bombay Prajna `l40` partition (`NVIDIA L40S`, 44.4 GiB VRAM)
- **Software Versions (pinned in manifests):** `python 3.11.15`, `torch 2.14.1+cu126`, `transformers 5.25.1`, `peft 0.22.0`, `bitsandbytes 0.50.2`, `accelerate 1.16.0`, `scikit-learn 1.9.1`, `huggingface_hub 2.5.0`.
- **R6 Hand-Written LoRA Parity:** `LoRALinear` (`src/lora_ft/models/lora_layer.py`) passed `pytest` parity against `peft` on forward outputs, input and adapter gradients, and outputs after one `AdamW` step (`atol` `1e-6` to `1e-5`); `merge()`/`unmerge()` are tested against the layer's own unmerged output. All training runs reported here used `peft`; `LoRALinear` is a verified reference implementation, not the layer used in the experiments.

---

## 9. Verified Resume Lines (Strict R9)

- Fine-tuned `Llama-3.2-3B` (`0.75%` trainable parameters, `r=16`) with bilingual LoRA for Hindi-English JSON intent and slot extraction on Amazon MASSIVE 1.1, reaching **67.33 ± 0.27%** Hindi Exact Match (**74.28%** English) vs. **0.20%** zero-shot, **17.10%** 8-shot, **49.58%** TF-IDF+SGD, and **63.50%** `XLM-R-base` over 5 seeds; on a self-written **61-utterance** native-Hindi check set, the Hindi-only adapter kept **91.80%** intent accuracy (**60.66%** EM, single seed) vs. **49.18%** EM for `XLM-R` (5-seed mean).
- Measured accuracy, VRAM, and latency per 1,000 examples across **21 MASSIVE configurations** (`TF-IDF`, `0/8-shot`, `Qwen3-8B`, `XLM-R`, `MuRIL`, `LoRA`, `QLoRA`; 5 seeds each, 0-shot 1 run) plus **8 fresh-set configurations**, showing that LoRA dominates below `~1.1k` labels (**+15.06 EM** over `XLM-R` at `10%` data), while 4-bit QLoRA saves **2.16 GiB** VRAM for **−0.41 EM** and `XLM-R` delivers `94%` of LoRA's accuracy at **`177×` lower latency** (`133.4 ms/1k` vs `23.6 s/1k`) on full data.
- Implemented a PyTorch `LoRALinear` layer from scratch with `merge()`/`unmerge()` support and verified exact forward, gradient, and weight-delta parity against `peft`.
