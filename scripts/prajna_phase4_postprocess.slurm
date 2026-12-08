#!/bin/bash
#SBATCH --job-name=lora_p4_post
#SBATCH --partition=debug
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output=runs/phase4/slurm_post_%j.out
#SBATCH --error=runs/phase4/slurm_post_%j.err

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p "$REPO_DIR/runs/phase4"

if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "${LORA_FT_ENV:-lora-ft}"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0

echo "=== Generating Phase 4 Results Table from Saved Run Files ==="
python -m lora_ft.eval.report \
  --runs-dir runs \
  --out-md runs/results_table.md \
  --out-json runs/results_table.json

HI_PREDS=$(ls -1 runs/phase3/final_lora_r*_hi/hi-IN/test_predictions_seed42.jsonl 2>/dev/null | head -n 1 || true)
EN_PREDS=$(ls -1 runs/phase3/final_lora_r*_en/en-US/test_predictions_seed42.jsonl 2>/dev/null | head -n 1 || true)

if [[ -n "$HI_PREDS" ]]; then
  echo "=== Exporting 60 hi-IN errors from $HI_PREDS ==="
  python -m lora_ft.eval.report \
    --runs-dir runs \
    --out-md runs/results_table.md \
    --out-json runs/results_table.json \
    --error-preds "$HI_PREDS" \
    --error-out runs/phase4/error_analysis_hi.jsonl \
    --n-errors 60
fi

if [[ -n "$EN_PREDS" ]]; then
  echo "=== Exporting 60 en-US errors from $EN_PREDS ==="
  python -m lora_ft.eval.report \
    --runs-dir runs \
    --out-md runs/results_table.md \
    --out-json runs/results_table.json \
    --error-preds "$EN_PREDS" \
    --error-out runs/phase4/error_analysis_en.jsonl \
    --n-errors 60
fi
