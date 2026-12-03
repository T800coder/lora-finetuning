# Project Decisions & Specification Baseline

Status: **Phase 0 (Feasibility & Verification)**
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
| B1 | Base-model shortlist (Phase 0) | `Qwen/Qwen3-1.7B-Base` (Apache 2.0), `Qwen/Qwen3-4B-Base` (Apache 2.0), `meta-llama/Llama-3.2-1B` (gated), `meta-llama/Llama-3.2-3B` (gated), `google/gemma-3-1b-pt` (gated). Final model chosen after Phase 0 fertility, VRAM, and smoke measurements. |
| B2 | PEFT Method | **LoRA sweep + QLoRA** (4-bit NF4) on the best LoRA configuration |
| B3 | Controlled variables | **Rank (`r`)** and **training language** (`hi-IN`, `en-US`, bilingual) |
| B4 | Encoder baseline | **Multilingual encoder** (`FacebookAI/xlm-roberta-base` / `google/muril-base-cased`) with joint intent + token-level slot heads |
| B5 | Large-model comparison | Local open **4-bit `Qwen/Qwen3-8B`**; commercial API comparison deferred until Phase 0 yields measured cost/throughput estimates |

### C. Compute, Budget, and Seeds

| # | Decision | Locked Choice |
|---|---|---|
| C1 | Compute | **Prajna cluster** (`ssh prajna`, `24b0400@prajna.iitb.ac.in`, Prof. Aditya Desai approved; SLURM partition `dgx`, offline compute nodes) |
| C2 | Budget | **$0** until Phase 0 cost estimate is available |
| C3 | Schedule | Gated by Phases P0–P5 |
| C4 | Seeds | **3 seeds** for hyperparameter sweeps; **5 seeds** for final reported table rows |

### D. Evaluation

| # | Decision | Locked Choice |
|---|---|---|
| D1 | Headline metric | **Exact Match** (joint intent + exact slot match). Supporting diagnostics: Intent Accuracy, Slot Micro-F1, JSON Validity Rate |
| D2 | Cost and latency | Measured per **1,000 examples** on the same Prajna GPU |
| D3 | Robustness check | Hand-labelled contamination-guard test set (A5) |
| D4 | Data-efficiency curve | Varying training fraction (e.g. 1%, 10%, 100%) for **LoRA and encoder baselines only** |

### E & F. Release and Credentials

| # | Decision | Locked Choice |
|---|---|---|
| E1–E5 | Repository & adapters | Public GitHub repo (`lora-finetuning`) + Hugging Face adapter upload (subject to selected base model's licence terms) |
| F | Credentials | `HF_TOKEN` stored strictly in local `.env` (gitignored, never committed) |

---

## Phase 0 Findings & Open Questions

1. **JSON slot representation (`A3`) — RESOLVED (`pairs`)**:
   Verified on Amazon MASSIVE 1.1 (`tarball_sha256=4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577`, `alignment_mismatch=0` on all 16,521 rows per locale):
   - **`hi-IN`**: `533 / 16,521` rows (`3.226%` overall, `4.8%` of slotted rows; `374` train / `72` dev / `87` test) contain repeated slot types (`527` with distinct values, led by `currency_name`, `place_name`, `time`, `date`, `event_name`).
   - **`en-US`**: `505 / 16,521` rows (`3.057%` overall, `4.539%` of slotted rows; `361` train / `67` dev / `77` test) contain repeated slot types (`500` with distinct values).
   - **Decision**: Adopt ordered list-of-pairs `{"intent": "...", "slots": [["slot_type", "value"], ...]}` rather than flat `dict` (which would silently drop ~3.2% of utterances).
2. **Base model selection (`B1`) — PENDING PRAJNA GPU PROBE**: Compare tokenizer fertility (`tokens/utt` and `tokens/word` on `hi-IN` vs `en-US`), bf16/4-bit VRAM footprint, and 1-step smoke run across the 5 shortlisted models on 1 Prajna GPU.
3. **Commercial API scope (`B5` / `C2`) — PENDING PRAJNA GPU PROBE**: Decide whether to include an API row once Phase 0 measures local throughput and estimates token count per 1,000 examples.
