#!/bin/bash
#SBATCH --job-name=lora_p3_final
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=06:00:00
#SBATCH --output=runs/phase3/slurm_final_%j.out
#SBATCH --error=runs/phase3/slurm_final_%j.err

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
BEST_R="${BEST_R:-16}"

echo "=== 1. Final 5-seed bf16 LoRA (r=$BEST_R): hi-IN, en-US, bilingual ==="
python -m lora_ft.training.lora_sft \
  --model-id "$MODEL_ID" \
  --out-dir "runs/phase3/final_lora_r${BEST_R}_hi" \
  --train-locales hi-IN \
  --eval-locales hi-IN \
  --lora-r "$BEST_R" \
  --epochs 3 \
  --lr 2e-4 \
  --seeds 42 43 44 45 46 \
  --eval-test \
  --local-files-only

python -m lora_ft.training.lora_sft \
  --model-id "$MODEL_ID" \
  --out-dir "runs/phase3/final_lora_r${BEST_R}_en" \
  --train-locales en-US \
  --eval-locales en-US \
  --lora-r "$BEST_R" \
  --epochs 3 \
  --lr 2e-4 \
  --seeds 42 43 44 45 46 \
  --eval-test \
  --local-files-only

python -m lora_ft.training.lora_sft \
  --model-id "$MODEL_ID" \
  --out-dir "runs/phase3/final_lora_r${BEST_R}_bilingual" \
  --train-locales hi-IN en-US \
  --eval-locales hi-IN en-US \
  --lora-r "$BEST_R" \
  --epochs 3 \
  --lr 2e-4 \
  --seeds 42 43 44 45 46 \
  --eval-test \
  --local-files-only

echo "=== 2. Final 5-seed 4-bit QLoRA (r=$BEST_R): hi-IN & en-US ==="
python -m lora_ft.training.lora_sft \
  --model-id "$MODEL_ID" \
  --out-dir "runs/phase3/final_qlora_r${BEST_R}_hi" \
  --train-locales hi-IN \
  --eval-locales hi-IN \
  --lora-r "$BEST_R" \
  --load-in-4bit \
  --epochs 3 \
  --lr 2e-4 \
  --seeds 42 43 44 45 46 \
  --eval-test \
  --local-files-only

python -m lora_ft.training.lora_sft \
  --model-id "$MODEL_ID" \
  --out-dir "runs/phase3/final_qlora_r${BEST_R}_en" \
  --train-locales en-US \
  --eval-locales en-US \
  --lora-r "$BEST_R" \
  --load-in-4bit \
  --epochs 3 \
  --lr 2e-4 \
  --seeds 42 43 44 45 46 \
  --eval-test \
  --local-files-only

echo "=== 3. D4 Data-Efficiency Curve for LoRA (hi-IN 1% & 10%, 5 seeds) ==="
python -m lora_ft.training.lora_sft \
  --model-id "$MODEL_ID" \
  --out-dir "runs/phase3/final_lora_r${BEST_R}_hi_1pct" \
  --train-locales hi-IN \
  --eval-locales hi-IN \
  --train-split train_1pct \
  --lora-r "$BEST_R" \
  --epochs 6 \
  --lr 2e-4 \
  --seeds 42 43 44 45 46 \
  --eval-test \
  --local-files-only

python -m lora_ft.training.lora_sft \
  --model-id "$MODEL_ID" \
  --out-dir "runs/phase3/final_lora_r${BEST_R}_hi_10pct" \
  --train-locales hi-IN \
  --eval-locales hi-IN \
  --train-split train_10pct \
  --lora-r "$BEST_R" \
  --epochs 4 \
  --lr 2e-4 \
  --seeds 42 43 44 45 46 \
  --eval-test \
  --local-files-only
