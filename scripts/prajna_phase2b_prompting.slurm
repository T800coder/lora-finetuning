#!/bin/bash
#SBATCH --job-name=lora_phase2b
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=runs/phase2/slurm_%j.out
#SBATCH --error=runs/phase2/slurm_%j.err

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

if [[ ! -f "$REPO_DIR/data/processed/massive-1.1/splits_manifest.json" ]]; then
  python -m lora_ft.data.splits
fi

echo "=== 1. Llama-3.2-3B Zero-Shot (k=0, bf16) ==="
python -m lora_ft.baselines.prompting \
  --model-id meta-llama/Llama-3.2-3B \
  --out-dir runs/phase2/llama32_3b_zeroshot \
  --k-shot 0 \
  --batch-size 64 \
  --local-files-only

echo "=== 2. Llama-3.2-3B Few-Shot (k=8, bf16, 5 seeds) ==="
python -m lora_ft.baselines.prompting \
  --model-id meta-llama/Llama-3.2-3B \
  --out-dir runs/phase2/llama32_3b_8shot \
  --k-shot 8 \
  --seeds 42 43 44 45 46 \
  --batch-size 32 \
  --local-files-only

echo "=== 3. Qwen3-8B Few-Shot (k=8, 4-bit NF4, 5 seeds) ==="
python -m lora_ft.baselines.prompting \
  --model-id Qwen/Qwen3-8B \
  --out-dir runs/phase2/qwen3_8b_4bit_8shot \
  --k-shot 8 \
  --seeds 42 43 44 45 46 \
  --batch-size 32 \
  --load-in-4bit \
  --local-files-only
