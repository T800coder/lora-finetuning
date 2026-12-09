# Hindi-English Intent & Slot Extraction (LoRA / QLoRA)

Controlled empirical study on **Amazon MASSIVE 1.1** (`hi-IN` headline + `en-US` parallel comparison, 60 intents, 55 slot types) answering one question with measured evidence:

> *When does fine-tuning a small open language model (`meta-llama/Llama-3.2-3B`) with LoRA/QLoRA beat cheaper options (classical TF-IDF + SGD, zero/few-shot prompting, fine-tuned multilingual encoders) and a larger local open model (`Qwen/Qwen3-8B` 4-bit), once accuracy (**Exact Match**), measured GPU/CPU latency, and VRAM are all counted?*

- Full decisions & requirements (`R1`–`R9`): [`DECISIONS.md`](DECISIONS.md)
- Complete experimental tables & ablations: [`docs/RESULTS.md`](docs/RESULTS.md)
- Hand-categorised error analysis (`n = 60`, R8): [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md)
- Interview defence notes & `LoRALinear` walkthrough: [`docs/DEFENCE_NOTES.md`](docs/DEFENCE_NOTES.md)

---

## Headline Results (`hi-IN` & `en-US` Held-Out Test, `n = 2,974`)

All final rows report **mean ± std over 5 seeds (`42–46`)**, except `Llama-3.2-3B` 0-shot greedy (`1` deterministic seed). All GPU runs were measured on a single **NVIDIA L40S (44.4 GiB)** node; classical baselines ran on CPU.

| Method | `hi-IN` EM (Headline) | `hi-IN` Unseen EM (`n=2,841`) | `en-US` EM | Latency `ms/1k` (`hi-IN`) | Eval Peak VRAM |
|---|---:|---:|---:|---:|---:|
| **`Llama-3.2-3B` LoRA `r=16` (`hi+en` bilingual)** | **67.33 ± 0.27%** | **66.45 ± 0.28%** | 74.28 ± 0.30% | 23,558.8 (GPU) | 9.53 GiB |
| `Llama-3.2-3B` LoRA `r=16` (monolingual) | 66.70 ± 0.31% | 65.85 ± 0.34% | **74.33 ± 0.11%** | 23,802.4 (GPU) | 9.53 GiB |
| `Llama-3.2-3B` 4-bit NF4 QLoRA `r=16` | 66.29 ± 0.41% | 65.41 ± 0.43% | 74.08 ± 0.57% | 35,445.2 (GPU) | 8.45 GiB |
| `FacebookAI/xlm-roberta-base` (`lr=5e-5`) | 63.50 ± 0.19% | 62.48 ± 0.21% | 70.78 ± 0.25% | **133.4 (GPU)** | **4.29 GiB** |
| `Classical TF-IDF + SGD` (`alpha=1e-5`) | 49.58 ± 0.99% | 48.16 ± 0.99% | 54.16 ± 1.38% | **62.8 (CPU)** | CPU |
| `google/muril-base-cased` (`lr=5e-5`) | 26.05 ± 2.07% | 25.44 ± 1.93% | — | 127.9 (GPU) | 3.67 GiB |
| `Qwen/Qwen3-8B` 4-bit 8-shot | 18.30 ± 1.96% | 17.37 ± 1.86% | 20.81 ± 2.34% | 247,115.8 (GPU) | 14.52 GiB |
| `Llama-3.2-3B` `bf16` 8-shot | 17.10 ± 2.03% | 16.26 ± 1.98% | 18.68 ± 1.84% | 78,767.8 (GPU) | 10.81 GiB |
| `Llama-3.2-3B` `bf16` 0-shot (1 run) | 0.20% | 0.11% | 0.87% | 54,536.6 (GPU) | 11.44 GiB |

### Key Findings

1. **LoRA dominates in accuracy, low-data efficiency, and schema adherence:** Training only **`0.7511%`** of `Llama-3.2-3B` (`24,313,856 / 3,237,063,680` params, `r=16`) achieves `100.00%` valid Hindi JSON and beats `XLM-R-base` by **+3.83 EM** on `hi-IN` with the bilingual adapter (**+3.20 EM** for the Hindi-only adapter, which sees exactly the same `11,514` Hindi rows as `XLM-R`). On `10%` of the Hindi training split (`1,151` rows), LoRA scores **53.72 ± 0.55%** EM—beating `100%`-data Classical TF-IDF+SGD (`49.58%`) and `10%` `XLM-R` (`38.66%`). At `1%` data (`115` rows), LoRA reaches **24.29%** EM while `XLM-R` collapses to **2.17%**.
2. **Few-shot prompting fails on large strict schemas:** Even 4-bit `Qwen3-8B` 8-shot only reaches `18.30%` `hi-IN` EM while taking `247.1 s/1k` examples (`10.5×` slower than LoRA). The prompt lists all 60 valid intents but not the 55 slot types (the model only sees the slot names that appear in its 8 demonstrations), so part of this gap may be prompt design rather than model capacity; slot F1 is the metric most affected.
3. **4-bit QLoRA trades speed for VRAM:** `qlora_4bit_r16` saves **2.16 GiB** of Hindi training peak VRAM (`5.71 GiB` vs `7.87 GiB`) for only **−0.41 EM** on `hi-IN`, while running `1.49×` slower at unmerged inference.
4. **Encoders & classical win on serving latency at full data:** With all `11,514` labels, `XLM-R-base` achieves `94%` of LoRA's Hindi Exact Match (`63.50%`) at **`177×` lower latency** (`133.4 ms/1k`).
5. **What the Hindi errors look like (`hi-IN` trails `en-US` by `7.63` points, `66.70%` vs `74.33%`):** Hand-reading 60 Hindi test mistakes ([`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md)) shows **`23.3%`** are postposition/modifier span differences (`भारत` vs `भारत में`, `तीन बजे` vs `तीन`) and **`15.0%`** are crowd-translation/gold-label noise in MASSIVE `hi-IN`. No matching English sample was hand-read, so how much of the 7.63-point gap these categories explain is not measured.

### Contamination-Guard Evaluation (`Decision A5`, `n = 61` Fresh Native Hindi)

Scored on **61 native-Hindi utterances written for this project** across all **60 intents** ([`data/hand_labelled/hi_IN_fresh.jsonl`](data/hand_labelled/hi_IN_fresh.jsonl), SLURM Job `427269`). No utterance matches MASSIVE as an exact string, but all 61 end in punctuation (MASSIVE utterances almost never do) and the overlap check only normalised case and whitespace. Once trailing punctuation is removed, **4 of 61 match a MASSIVE utterance**: `fresh_037` (train `4805`), `fresh_051` (train `3042`), `fresh_069` (test `3030`) and `fresh_075` (train `4639`). The other 57 have no match even after that normalisation.

Read this table with three caveats: (1) `n = 61`, so one utterance moves a score by `1.64 pp`, and the 95% Wilson interval around `60.66%` (`37 / 61`) is `48.1%` to `71.9%`; (2) the three LoRA/QLoRA rows are **one seed (42)** while the encoder, classical and 8-shot rows are 5-seed means; (3) adapters were decoded at batch size `8` here versus `64` on MASSIVE, so latencies are not comparable with the main table.

| Run | EM | Intent Acc | Slot F1 | Latency `ms/1k` |
|---|---:|---:|---:|---:|
| **`Llama-3.2-3B` LoRA `r=16` (`hi-IN`, seed 42)** | **60.66%** | **91.80%** | **79.31%** | 50,131.4 (GPU) |
| `Llama-3.2-3B` LoRA `r=16` (`hi+en`, seed 42) | 57.38% | 90.16% | 76.84% | 52,707.4 (GPU) |
| `Llama-3.2-3B` 4-bit QLoRA `r=16` (`hi-IN`, seed 42) | 55.74% | 91.80% | 76.47% | 69,010.0 (GPU) |
| `XLM-R-base` (5 seeds) | 49.18 ± 3.84% | 87.54 ± 1.87% | 67.79 ± 4.10% | **157.2 (GPU)** |
| `Classical TF-IDF + SGD` (5 seeds) | 28.20 ± 0.73% | 75.08 ± 0.73% | 55.26 ± 2.18% | **295.6 (CPU)** |
| `Llama-3.2-3B` 8-shot (5 seeds) | 21.31 ± 4.18% | 75.74 ± 2.14% | 14.05 ± 3.80% | 110,239.7 (GPU) |
| `Qwen/Qwen3-8B` 4-bit 8-shot (5 seeds) | 18.36 ± 4.69% | 85.25 ± 3.67% | 16.49 ± 3.44% | 403,969.5 (GPU) |
| `Llama-3.2-3B` 0-shot | 0.00% | 52.46% | 0.00% | 104,605.8 (GPU) |

On this fresh set, which includes modern entities and English-script words in `10 / 61` utterances (`Swiggy`, `Uber`, `Blinding Lights`, `NVIDIA`), the Hindi-only LoRA adapter keeps **91.80%** intent accuracy (`56 / 61`) and its Exact Match falls from `66.85%` (same seed-42 checkpoint on MASSIVE test) to `60.66%`. That is consistent with the model having learnt the task rather than memorised MASSIVE, but 61 utterances and one seed cannot rule contamination out. Its Exact-Match lead over `XLM-R-base` is `+11.48 pp` (`60.66%` vs `49.18%`, about 7 utterances) versus `+3.20 pp` on MASSIVE; the direction is encouraging, the size is uncertain. The bilingual adapter, best on MASSIVE, scores `57.38%` here.

---

## Repository Layout

```
configs/                      Experiment YAML configs (phase0.yaml)
data/hand_labelled/           Decision A5 fresh native-Hindi set (`hi_IN_fresh.jsonl`) + cheatsheet/CSV kit
docs/
  RESULTS.md                  Complete tables, ablations, data-efficiency curve, resume lines
  ERROR_ANALYSIS.md           R8 hand-categorised Hindi error analysis (60 sampled errors)
  error_analysis_hi.jsonl     Annotated 60-row JSONL behind ERROR_ANALYSIS.md
  DEFENCE_NOTES.md            Interview Q&A + LoRALinear & SFT training-loop walkthroughs
scripts/
  download_models.py          Stage Hugging Face models for offline compute nodes
  run_phase0.sh               Phase 0 staging & execution helper
  prajna_phase0.slurm         Phase 0 SLURM job (fertility, VRAM, 1-step smoke check)
  prajna_phase2b_prompting.slurm   Phase 2B (Llama-3.2-3B 0/8-shot, Qwen3-8B 4-bit 8-shot)
  prajna_phase2c_encoders.slurm    Phase 2C (XLM-R-base, MuRIL-base-cased, D4 1%/10%)
  prajna_phase3_lora_sweep.slurm   Phase 3 dev rank sweep (r=4,8,16,32) & en/bilingual
  prajna_phase3_final_lora.slurm   Phase 3 5-seed final bf16 LoRA + D4 1%/10%
  prajna_phase3_final_qlora.slurm  Phase 3 5-seed final 4-bit QLoRA
  prajna_phase4_postprocess.slurm  Phase 4 table aggregation & error sampling
  prajna_phase4_fresh_eval.slurm   Phase 4 Decision A5 contamination-guard evaluation
src/lora_ft/
  data/massive.py             Direct Amazon MASSIVE 1.1 downloader + inspection
  data/splits.py              Deterministic canonical splits + SHA-256 manifest + D4 subsets
  data/hand_labelled.py       Decision A5 cheatsheet, UTF-8-BOM CSV kit & validator
  models/lora_layer.py        Hand-written PyTorch LoRALinear + merge/unmerge + injection (R6)
  baselines/classical.py      Phase 2A TF-IDF + SGD intent & BIO slot baseline (R1)
  baselines/prompting.py      Phase 2B 0-shot / k-shot prompting + timing harness (R2, B5)
  baselines/encoder.py        Phase 2C multilingual encoder intent + BIO slot baseline (B4)
  training/lora_sft.py        Phase 3 LoRA / QLoRA SFT trainer (prompt masking, grad accum)
  eval/metrics.py             Strict JSON parser, Exact Match, Unseen EM, Slot Micro-F1
  eval/report.py              Results table aggregator & R8 error sampler
  eval/fresh_eval.py          Decision A5 fresh-set evaluator across all model families
  phase0/probe.py             Tokenizer fertility & VRAM probes
  manifest.py                 Reproducibility manifest writer (git commit, data SHA-256, env, R7)
tests/                        38 unit & PEFT-parity tests (R6)
```

---

## Reproduction Guide

### 1. Local Environment & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest          # runs 38 unit tests including LoRALinear parity vs PEFT (R6)
ruff check src tests
mypy src
```

### 2. Data Preparation & Classical Baseline (Phase 0–2A, CPU)

```bash
# Download & inspect Amazon MASSIVE 1.1 (hi-IN + en-US)
python -m lora_ft.data.massive \
  --data-dir data/raw/massive-1.1 \
  --report-out runs/phase0/massive_inspection.json

# Freeze canonical splits + 1%/10% D4 subsets + split manifest
python -m lora_ft.data.splits \
  --raw-dir data/raw/massive-1.1 \
  --out-dir data/processed/massive-1.1

# Run Phase 2A TF-IDF + SGD baseline (dev alpha sweep + 5-seed test)
python -m lora_ft.baselines.classical --locale hi-IN
python -m lora_ft.baselines.classical --locale en-US
```

### 3. GPU Experiments (Prajna SLURM / Single GPU, Offline Node Mode)

Stage models on the login node with `HF_TOKEN` inside a gitignored `.env`, then submit phases in order:

```bash
bash scripts/run_phase0.sh --mode prep
sbatch scripts/prajna_phase0.slurm
sbatch scripts/prajna_phase2b_prompting.slurm
sbatch scripts/prajna_phase2c_encoders.slurm
sbatch scripts/prajna_phase3_lora_sweep.slurm
sbatch scripts/prajna_phase3_final_lora.slurm
sbatch scripts/prajna_phase3_final_qlora.slurm
```

Aggregate saved run files and extract an R8 error-analysis sample:

```bash
python -m lora_ft.eval.report \
  --runs-dir runs \
  --out-md runs/results_table.md \
  --out-json runs/results_table.json
```

---

## Licences & Attribution

- **Dataset:** Amazon MASSIVE 1.1 is released under **CC BY 4.0**.
- **Base Models:** `meta-llama/Llama-3.2-3B` is governed by the **Llama 3.2 Community License** ("Built with Llama"); `Qwen/Qwen3-8B` and `Qwen3-1.7B/4B-Base` are Apache 2.0; `FacebookAI/xlm-roberta-base` is MIT; `google/muril-base-cased` is Apache 2.0.
