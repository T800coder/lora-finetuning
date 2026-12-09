# Project Decisions & Specification Baseline

Status: **Phase 0–5 & Decision A5 Complete (Published on GitHub)**
Owner: Ishitva Yadav
Source brief: `/Users/ishitvayadav/Downloads/lora_finetuning_design.md`

## Central Research Question

> When does fine-tuning a small open language model with LoRA/QLoRA for Hindi-English intent classification and slot extraction beat cheaper options (a classical TF-IDF/linear model, zero/few-shot prompting of the same base model, or a fine-tuned multilingual encoder) and a much larger model, once accuracy, measured cost, and latency are all counted?

---

## Fixed Requirements (R1–R9, Non-Negotiable)

| # | Requirement | Implementation Hook |
|---|---|---|
| R1 | At least one classical baseline (TF-IDF + logistic regression / linear model) on the same train/test split | Phase 2 |
| R2 | Base model scored without fine-tuning (zero-shot and few-shot) before any training | Phase 2 |
| R3 | Test set fixed before training starts and touched once per final configuration; tuning uses validation (`dev`) only | Phase 1–4 |
| R4 | Every reported number is a mean over >1 seed with spread shown (3 seeds for sweeps, 5 seeds for final rows) | Phase 2–4 |
| R5 | Cost and latency measured (not estimated) on the same Prajna GPU (plus CPU for classical) | Phase 2–4 |
| R6 | Hand-written PyTorch LoRA layer verified against `peft` and reference math on a small test case | `src/lora_ft/models/lora_layer.py`, `tests/test_lora_layer.py` |
| R7 | Every run writes a manifest: git commit, data hash, model ID, config, seed | `src/lora_ft/manifest.py` |
| R8 | Error analysis: at least 50 test mistakes read and categorised by hand | Phase 4 |
| R9 | No number enters `README.md` or resume lines unless produced by a saved run | Phase 4–5 |

---

## Locked Decisions

### A. Task and Data

| # | Decision | Locked Choice |
|---|---|---|
| A1 | Domain | **Non-finance** (general virtual assistant NLU commands) |
| A2 | Language | Headline on **Hindi (`hi-IN`)**, parallel **English (`en-US`)** comparison |
| A3 | Task type | Joint **intent classification + slot extraction as JSON** *(exact slot representation — list-of-pairs vs dict — decided by Phase 0 duplicate-slot count inspection)* |
| A4 | Dataset | **Amazon MASSIVE 1.1** (`hi-IN` and `en-US`, CC BY 4.0, 60 intents, 55 slot types; 11,514 train / 2,033 dev / 2,974 test per language), downloaded directly from Amazon S3 (`https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz`) |
| A5 | Hand-labelled test set | Fresh **100–200 hand-labelled examples** created by Ishitva to guard against pretraining contamination |

### B. Model and Method

| # | Decision | Locked Choice |
|---|---|---|
| B1 | Primary base model | **`meta-llama/Llama-3.2-3B`** (locked after Phase 0: `2.56×` `hi/en` fertility vs `4.33×` for Qwen3, `8.301 GiB` bf16 / `5.785 GiB` 4-bit QLoRA peak VRAM, already staged on Prajna). |
| B2 | PEFT Method | **LoRA sweep + QLoRA** (4-bit NF4) on the best LoRA configuration |
| B3 | Controlled variables | **Rank (`r`)** and **training language** (`hi-IN`, `en-US`, bilingual) |
| B4 | Encoder baseline | **Multilingual encoder** (`FacebookAI/xlm-roberta-base` / `google/muril-base-cased`) with joint intent + token-level slot heads |
| B5 | Large-model comparison | Local open **4-bit `Qwen/Qwen3-8B`** (`$0` cost); commercial API comparison dropped to keep total spend at `$0`. |

### C. Compute, Budget, and Seeds

| # | Decision | Locked Choice |
|---|---|---|
| C1 | Compute | **Prajna cluster** (`ssh prajna`, `24b0400@prajna.iitb.ac.in`, Prof. Aditya Desai approved; `l40` / `dgx` / `a40` partitions, offline compute nodes) |
| C2 | Budget | **$0** (locked free-only; all baselines and comparisons run locally on Prajna) |
| C3 | Schedule | Gated by Phases P0–P5 |
| C4 | Seeds | **3 seeds** for hyperparameter sweeps; **5 seeds** for final reported table rows |

### D. Evaluation

| # | Decision | Locked Choice |
|---|---|---|
| D1 | Headline metric | **Exact Match** (intent exact + slot multiset exact). Supporting diagnostics: Strict Ordered Exact Match, Intent Accuracy, Slot Micro-F1, JSON Validity Rate. Report both Full Test and Dedup Unseen Test (`not in_train_exact`). |
| D2 | Cost and latency | Measured per **1,000 examples** on the same Prajna GPU |
| D3 | Robustness check | Hand-labelled contamination-guard test set (A5) |
| D4 | Data-efficiency curve | Varying training fraction (e.g. 1%, 10%, 100%) for **LoRA and encoder baselines only** |

### E & F. Release and Credentials

| # | Decision | Locked Choice |
|---|---|---|
| E1–E5 | Repository & adapters | Public GitHub repo (`lora-finetuning`) + Hugging Face adapter upload (subject to selected base model's licence terms) |
| F | Credentials | `HF_TOKEN` stored strictly in local `.env` (gitignored, never committed) |

---

## Phase 0 Findings (Verified on Prajna — SLURM Job `422347`)

- **Compute & Environment:** `cn40-l40.prajna.iitb.ac.in` (`NVIDIA L40S`, 44.4 GiB), repo commit `67503d0`, `pytest` **16/16 passed**.
- **Pinned Prajna versions:** `python 3.11.15`, `torch 2.14.1+cu126`, `transformers 5.25.1`, `peft 0.22.0`, `bitsandbytes 0.50.2`, `accelerate 1.16.0`, `scikit-learn 1.9.1`, `huggingface_hub 2.5.0`.
- **Dataset hash (`hi-IN` + `en-US`):** `71828eca078debdbdfbc2a3ca093c432114d04b30ff235fb20e2bcf824deb0dd`

1. **JSON slot representation (`A3`) — RESOLVED (`pairs`)**:
   Verified on Amazon MASSIVE 1.1 (`tarball_sha256=4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577`, `alignment_mismatch=0` on all 16,521 rows per locale):
   - **`hi-IN`**: `533 / 16,521` rows (`3.226%` overall, `4.8%` of slotted rows; `374` train / `72` dev / `87` test) contain repeated slot types (`527` with distinct values, led by `currency_name`, `place_name`, `time`, `date`, `event_name`).
   - **`en-US`**: `505 / 16,521` rows (`3.057%` overall, `4.539%` of slotted rows; `361` train / `67` dev / `77` test) contain repeated slot types (`500` with distinct values).
   - **Decision**: Adopt ordered list-of-pairs `{"intent": "...", "slots": [["slot_type", "value"], ...]}` rather than flat `dict` (which would silently drop ~3.2% of utterances).
2. **Base model selection (`B1`) — RESOLVED (`meta-llama/Llama-3.2-3B`)**:
   Measured across all `2,033` parallel `dev` examples (`LoRA r=16, alpha=32`, `batch_size=4`):

   | Model | Status | `hi` tok/utt (max SFT) | `en` tok/utt (max SFT) | `hi/en` ratio | bf16 Peak VRAM (GiB) | 4-bit Peak VRAM (GiB) | bf16 Smoke Loss | 4-bit Smoke Loss |
   |---|---|---:|---:|---:|---:|---:|---:|---:|
   | `Qwen/Qwen3-1.7B-Base` | `ok` | 32.085 (187) | 7.405 (92) | 4.33× | 5.695 | 4.952 | 1.0563 | 1.1532 |
   | `Qwen/Qwen3-4B-Base` | `ok` | 32.085 (187) | 7.405 (92) | 4.33× | 11.692 | 8.584 | 1.0391 | 1.1600 |
   | `meta-llama/Llama-3.2-1B` | `ok` | 18.949 (129) | 7.403 (93) | 2.56× | 3.620 | 3.104 | 1.7274 | 1.7954 |
   | `meta-llama/Llama-3.2-3B` | `ok` | 18.949 (129) | 7.403 (93) | 2.56× | 8.301 | 5.785 | 1.5962 | 1.6183 |
   | `google/gemma-3-1b-pt` | `blocked_load_error` | — | — | — | — | — | — | — |

   - **Decision**: Select `meta-llama/Llama-3.2-3B` as the primary base model (`2.56×` Hindi fertility cuts Hindi sequence length by 41% vs Qwen3's `4.33×` and fits comfortably in `8.30 GiB` bf16 / `5.79 GiB` QLoRA on 1 L40S).
3. **Commercial API scope (`B5` / `C2`) — RESOLVED (`$0` / Local Open Only)**:
   No commercial API calls; keep total budget at `$0` and use local 4-bit `Qwen/Qwen3-8B` for the larger-model comparison.

---

## Completed Phases Summary (P1–P5)

- **Phase 1 (Data Splits):** Canonical splits and `1%` (`115`) / `10%` (`1,151`) stratified subsets frozen under `data/processed/massive-1.1/` (`combined_sha256: 374ca4485055a09d675f9e1db7e2ce3d6063d40b42486a9d0d5a9700980a20ad`).
- **Phase 2 (Baselines, SLURM Jobs `426254`, `426392`, `426255` + CPU Classical):** Completed Classical TF-IDF+SGD (`hi-IN` & `en-US`), `Llama-3.2-3B` 0-shot and 8-shot, `Qwen/Qwen3-8B` 4-bit 8-shot, `XLM-R-base` (`100%`, `10%`, `1%`), and `MuRIL-base-cased`.
- **Phase 3 (Fine-Tuning, SLURM Jobs `426256`, `426401`, `426402`):** 3-seed `dev` rank sweep (`r ∈ {4, 8, 16, 32}`) selected **`r = 16`** (`66.72%` dev EM, `0.7511%` trainable params). Completed 5-seed final `bf16` LoRA (`hi-IN`, `en-US`, bilingual `hi+en`, `D4` `1%` & `10%`) and 4-bit NF4 QLoRA (`hi-IN`, `en-US`). Best seed-42 adapters staged on Prajna under `~/lora-finetuning/runs/phase3/final_*/adapter_seed42/`.
- **Phase 4–5 & Decision A5 (Evaluation, R8 Error Analysis, Docs, Contamination Guard):** Generated [`docs/RESULTS.md`](docs/RESULTS.md), hand-categorised `60` `hi-IN` test errors in [`docs/error_analysis_hi.jsonl`](docs/error_analysis_hi.jsonl) / [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md), wrote [`docs/DEFENCE_NOTES.md`](docs/DEFENCE_NOTES.md), created and validated `61` native-Hindi utterances covering all `60` intents (below the `100`–`200` planned in A5; `4` match a MASSIVE utterance once trailing punctuation is removed, see below) in [`data/hand_labelled/hi_IN_fresh.jsonl`](data/hand_labelled/hi_IN_fresh.jsonl) (`sha256: 7f7b31755791ef52ccbcd94119326885d8c427485d9fa21e7186ba5408096074`), evaluated all 8 baselines/adapters via SLURM Job `427269`, and published the repository at `https://github.com/T800coder/lora-finetuning`.
- **Remaining Optional Release Action:**
  - **Hugging Face** adapter upload (`final_lora_r16_bilingual/adapter_seed42` & `final_lora_r16_hi/adapter_seed42` on Prajna) with Llama 3.2 Community License attribution (if desired).

---

## Deviations from Locked Decisions & Known Limitations

Recorded so that every published number can be read correctly (added after a claim audit of commit `1b642c3`).

| Item | Locked Plan | What Actually Happened | Effect on Claims |
|---|---|---|---|
| A5 size | `100`–`200` fresh examples | `61` utterances, one or two per intent | One utterance moves a fresh-set score by `1.64 pp`; 95% interval on `60.66%` EM is `48.1%`–`71.9%` |
| A5 overlap | Zero overlap with MASSIVE | No exact string match, but all 61 rows end in punctuation and the check normalised only case and whitespace. Without trailing punctuation, `fresh_037`, `fresh_051`, `fresh_075` equal MASSIVE **train** utterances and `fresh_069` equals a MASSIVE **test** utterance | Describe the set as "written for this project", not "brand-new"; a rerun on the 57 clean rows (or replacing the 4) would remove the issue |
| R4 seeds | Every reported number a mean over >1 seed | Fresh-set LoRA/QLoRA rows are seed 42 only; 0-shot greedy is one deterministic run | Fresh-set LoRA vs baseline gaps carry no seed spread; present them as single-seed |
| R6 usage | Hand-written LoRA layer verified against `peft` | Verified (forward, gradients, one `AdamW` step). Training itself used `peft` | Say "implemented and verified", not "trained with" |
| D2 latency | Same GPU, per 1,000 examples | Fresh-set adapters decoded at batch `8` vs `64` on MASSIVE | Do not compare latency across the two evaluations |
| R8 sample | At least 50 errors read | `60` errors, the first 60 in test-file order (seed 42), not a random draw | Shares are indicative; no English sample, so the Hindi vs English gap is not decomposed |

