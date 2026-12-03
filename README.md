# Hindi-English Intent & Slot Extraction (LoRA / QLoRA)

Controlled study on **Amazon MASSIVE 1.1** (`hi-IN` headline + `en-US` parallel comparison) evaluating when fine-tuning a small open LLM with LoRA/QLoRA beats classical baselines, zero/few-shot prompting, a fine-tuned multilingual encoder, and a larger local open model on **Exact Match**, measured cost, and latency.

See [`DECISIONS.md`](DECISIONS.md) for all locked decisions, fixed requirements (`R1`–`R9`), and phase gates.

## Repository Layout

```
configs/          Experiment YAML configs (phase0.yaml, ...)
scripts/          Prajna staging & SLURM launchers (run_phase0.sh, prajna_phase0.slurm, ...)
src/lora_ft/
  data/           Direct Amazon MASSIVE 1.1 downloader, checksums, duplicate-slot inspector
  models/         Hand-written PyTorch LoRA layer verified against PEFT (R6)
  phase0/         Tokenizer fertility, VRAM footprint, and 1-step smoke training probes
  manifest.py     Run manifest writer (git commit, data SHA-256, model ID, config, seed)
tests/            Unit and parity tests
```

## Phase 0 Setup & Verification

### 1. Local Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Download and inspect Amazon MASSIVE 1.1 (`hi-IN` and `en-US`), including duplicate-slot statistics:

```bash
python -m lora_ft.data.massive \
  --data-dir data/raw/massive-1.1 \
  --report-out runs/phase0/massive_inspection.json
```

### 2. Prajna Cluster Phase 0

Prajna compute nodes are offline, so Phase 0 runs in two steps:

1. **Login node** (with optional `.env` containing `HF_TOKEN` for gated Llama 3.2 / Gemma 3 checkpoints):
   ```bash
   bash scripts/run_phase0.sh --mode prep
   ```
2. **Compute node** (1 GPU on `dgx` partition):
   ```bash
   sbatch scripts/prajna_phase0.slurm
   ```

Outputs are saved under `runs/phase0/` (`massive_inspection.json`, `model_staging.json`, `phase0_report.json`, `phase0_summary.md`, `manifest.json`).
