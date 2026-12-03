#!/bin/bash
#SBATCH --job-name=lora_phase0
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=runs/phase0/slurm_%j.out
#SBATCH --error=runs/phase0/slurm_%j.err

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p "$REPO_DIR/runs/phase0"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0

bash "$REPO_DIR/scripts/run_phase0.sh" --mode gpu
