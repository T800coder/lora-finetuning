#!/bin/bash
#SBATCH --job-name=lora_p3_sweep
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=06:00:00
#SBATCH --output=runs/phase3/slurm_sweep_%j.out
#SBATCH --error=runs/phase3/slurm_sweep_%j.err

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p "$REPO_DIR/runs/phase3"

if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "${LORA_FT_ENV:-lora-ft}"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

MODEL_ID="${MODEL_ID:-meta-llama/Llama-3.2-3B}"

echo "=== 1. Dev-only LoRA Rank Sweep (r=4, 8, 16, 32) on hi-IN (3 seeds) ==="
for R in 4 8 16 32; do
  python -m lora_ft.training.lora_sft \
    --model-id "$MODEL_ID" \
    --out-dir "runs/phase3/sweep_r${R}_hi" \
    --train-locales hi-IN \
    --eval-locales hi-IN \
    --lora-r "$R" \
    --epochs 3 \
    --lr 2e-4 \
    --batch-size 4 \
    --grad-accum 4 \
    --seeds 42 43 44 \
    --local-files-only
done

echo "=== 2. Dev-only Training Language Sweep (en-US & bilingual at r=16, 3 seeds) ==="
python -m lora_ft.training.lora_sft \
  --model-id "$MODEL_ID" \
  --out-dir "runs/phase3/sweep_r16_en" \
  --train-locales en-US \
  --eval-locales en-US hi-IN \
  --lora-r 16 \
  --epochs 3 \
  --lr 2e-4 \
  --batch-size 4 \
  --grad-accum 4 \
  --seeds 42 43 44 \
  --local-files-only

python -m lora_ft.training.lora_sft \
  --model-id "$MODEL_ID" \
  --out-dir "runs/phase3/sweep_r16_bilingual" \
  --train-locales hi-IN en-US \
  --eval-locales hi-IN en-US \
  --lora-r 16 \
  --epochs 3 \
  --lr 2e-4 \
  --batch-size 4 \
  --grad-accum 4 \
  --seeds 42 43 44 \
  --local-files-only
