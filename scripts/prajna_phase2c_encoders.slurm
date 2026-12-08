#!/bin/bash
#SBATCH --job-name=lora_phase2c
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=04:00:00
#SBATCH --output=runs/phase2/slurm_enc_%j.out
#SBATCH --error=runs/phase2/slurm_enc_%j.err

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p "$REPO_DIR/runs/phase2"

if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "${LORA_FT_ENV:-lora-ft}"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=== 1. XLM-RoBERTa-base (hi-IN & en-US, dev LR sweep + 5-seed test) ==="
python -m lora_ft.baselines.encoder \
  --model-id FacebookAI/xlm-roberta-base \
  --locales hi-IN en-US \
  --out-dir runs/phase2/xlmr_base \
  --lrs 2e-5 3e-5 5e-5 \
  --epochs 8 \
  --batch-size 32 \
  --local-files-only

echo "=== 2. MuRIL-base-cased (hi-IN, dev LR sweep + 5-seed test) ==="
python -m lora_ft.baselines.encoder \
  --model-id google/muril-base-cased \
  --locales hi-IN \
  --out-dir runs/phase2/muril_base \
  --lrs 2e-5 3e-5 5e-5 \
  --epochs 8 \
  --batch-size 32 \
  --local-files-only

echo "=== 3. D4 Data-Efficiency Curve for XLM-R (hi-IN 1% & 10%) ==="
BEST_XLMR_LR=$(python -c "import json; print(json.load(open('runs/phase2/xlmr_base/hi-IN/test_summary.json'))['best_lr'])")
for SPLIT in train_1pct train_10pct; do
  python -m lora_ft.baselines.encoder \
    --model-id FacebookAI/xlm-roberta-base \
    --locales hi-IN \
    --train-file "${SPLIT}.jsonl" \
    --out-dir "runs/phase2/xlmr_base_${SPLIT}" \
    --lr "$BEST_XLMR_LR" \
    --epochs 12 \
    --batch-size 16 \
    --local-files-only
done
