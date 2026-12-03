#!/bin/bash
# Phase 0 runner for IIT Bombay's Prajna cluster (and local GPU workstations).
#
# Prajna compute nodes are offline, so Phase 0 runs in two stages:
#   1. Login node (with internet):   bash scripts/run_phase0.sh --mode prep
#   2. Compute node (1 GPU via SLURM): sbatch scripts/prajna_phase0.slurm
# Or inside an interactive GPU allocation with staged files:
#   bash scripts/run_phase0.sh --mode gpu
#
# Optional flags:
#   --mode prep|gpu|all    (default: auto-detect; prep+submit if sbatch exists, else gpu)
#   --submit               (with --mode prep or all, submit scripts/prajna_phase0.slurm)
#   --env-name NAME        (conda env name, default: lora-ft)
#   --skip-model-download  (in prep mode, download MASSIVE 1.1 only)

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

MODE="auto"
SUBMIT=0
ENV_NAME="${LORA_FT_ENV:-lora-ft}"
SKIP_MODEL_DOWNLOAD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:?missing value for --mode}"
      shift 2
      ;;
    --submit)
      SUBMIT=1
      shift
      ;;
    --env-name)
      ENV_NAME="${2:?missing value for --env-name}"
      shift 2
      ;;
    --skip-model-download)
      SKIP_MODEL_DOWNLOAD=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

activate_env() {
  if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
      echo "[env] Creating conda environment '$ENV_NAME' (Python 3.11)..."
      conda create -y -n "$ENV_NAME" python=3.11
    fi
    conda activate "$ENV_NAME"
  elif [[ -d "$REPO_DIR/.venv" ]]; then
    # shellcheck disable=SC1091
    source "$REPO_DIR/.venv/bin/activate"
  else
    echo "[env] No conda at ~/miniconda3 or .venv found; using $(command -v python3)"
  fi
}

load_env_file() {
  if [[ -f "$REPO_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$REPO_DIR/.env"
    set +a
  fi
}

run_prep() {
  echo "=== Phase 0 Prep (environment, MASSIVE 1.1 dataset, model staging) ==="
  activate_env
  load_env_file

  python -m pip install --upgrade pip
  if [[ "$(uname -s)" == "Linux" ]]; then
    TORCH_INDEX="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
    echo "[env] Installing CUDA 12.6 PyTorch from $TORCH_INDEX..."
    python -m pip install --index-url "$TORCH_INDEX" "torch==2.14.1+cu126"
  fi
  python -m pip install -e ".[qlora,dev]"
  python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda)"

  mkdir -p "$REPO_DIR/runs/phase0" "$REPO_DIR/data/raw/massive-1.1" "$REPO_DIR/models"

  echo "=== Downloading and verifying Amazon MASSIVE 1.1 ==="
  python -m lora_ft.data.massive \
    --data-dir "$REPO_DIR/data/raw/massive-1.1" \
    --locales hi-IN en-US \
    --report-out "$REPO_DIR/runs/phase0/massive_inspection.json"

  if [[ "$SKIP_MODEL_DOWNLOAD" -eq 0 ]]; then
    echo "=== Staging shortlisted base models ==="
    python "$REPO_DIR/scripts/download_models.py" \
      --config "$REPO_DIR/configs/phase0.yaml" \
      --models-dir "$REPO_DIR/models" \
      --status-out "$REPO_DIR/runs/phase0/model_staging.json"
  fi
}

run_gpu() {
  echo "=== Phase 0 GPU Probe (unit tests, tokenizer fertility, VRAM & 1-step smoke check) ==="
  activate_env
  load_env_file

  mkdir -p "$REPO_DIR/runs/phase0"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  fi

  python -m pytest "$REPO_DIR/tests"

  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
  export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

  python -m lora_ft.phase0.probe \
    --config "$REPO_DIR/configs/phase0.yaml" \
    --data-dir "$REPO_DIR/data/raw/massive-1.1" \
    --local-models-dir "$REPO_DIR/models" \
    --out-dir "$REPO_DIR/runs/phase0" \
    --local-files-only \
    --require-cuda
}

if [[ "$MODE" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    MODE="gpu"
  else
    MODE="prep"
  fi
fi

case "$MODE" in
  prep)
    run_prep
    if [[ "$SUBMIT" -eq 1 ]]; then
      sbatch "$REPO_DIR/scripts/prajna_phase0.slurm"
    fi
    ;;
  gpu)
    run_gpu
    ;;
  all)
    run_prep
    if command -v sbatch >/dev/null 2>&1 && ! (command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1); then
      sbatch "$REPO_DIR/scripts/prajna_phase0.slurm"
    else
      run_gpu
    fi
    ;;
  *)
    echo "Invalid --mode '$MODE' (expected prep, gpu, or all)" >&2
    exit 2
    ;;
esac
