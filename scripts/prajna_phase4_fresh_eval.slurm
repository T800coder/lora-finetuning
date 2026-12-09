#!/bin/bash
#SBATCH --job-name=lora_p4_fresh
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:45:00
#SBATCH --output=runs/phase4/slurm_fresh_%j.out
#SBATCH --error=runs/phase4/slurm_fresh_%j.err

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p "$REPO_DIR/runs/phase4/fresh_eval"

if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate "${LORA_FT_ENV:-lora-ft}"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

COMMON_ARGS=(
  --splits-dir data/processed/massive-1.1
  --fresh-jsonl data/hand_labelled/hi_IN_fresh.jsonl
  --out-dir runs/phase4/fresh_eval
  --locale hi-IN
)

echo "=== 1. Classical TF-IDF + SGD (CPU, 5 seeds) ==="
python -m lora_ft.eval.fresh_eval classical "${COMMON_ARGS[@]}"

echo "=== 2. Prompting baselines (Llama-3.2-3B 0/8-shot, Qwen3-8B 4-bit 8-shot) ==="
python -m lora_ft.eval.fresh_eval prompting "${COMMON_ARGS[@]}" --local-files-only

echo "=== 3. Fine-tuned LoRA & QLoRA adapters (seed 42 checkpoints) ==="
python -m lora_ft.eval.fresh_eval adapters "${COMMON_ARGS[@]}" --local-files-only

echo "=== 4. Multilingual encoder (XLM-R-base, 5 seeds) ==="
python -m lora_ft.eval.fresh_eval encoder "${COMMON_ARGS[@]}" --local-files-only

echo "=== 5. Aggregate A5 fresh evaluation table ==="
python -m lora_ft.eval.fresh_eval summarize --out-dir runs/phase4/fresh_eval
