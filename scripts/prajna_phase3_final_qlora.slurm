#!/bin/bash
#SBATCH --job-name=lora_p3_final_q4
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=06:00:00
#SBATCH --output=runs/phase3/slurm_final_q4_%j.out
#SBATCH --error=runs/phase3/slurm_final_q4_%j.err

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

if [[ -z "${BEST_R:-}" ]]; then
  BEST_R=$(python - <<'PY'
import json, sys
from pathlib import Path

best_r = None
best_em = -1.0
for r in (4, 8, 16, 32):
    p = Path(f"runs/phase3/sweep_r{r}_hi/dev_summary.json")
    if not p.exists():
        print(f"[warn] missing {p}", file=sys.stderr)
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    em = float(d["dev_by_locale"]["hi-IN"]["exact_match"]["mean"])
    print(f"[sweep] r={r} dev_em={em*100:.2f}%", file=sys.stderr)
    if em > best_em:
        best_em = em
        best_r = r

if best_r is None:
    raise SystemExit("No sweep_r*_hi/dev_summary.json found to select BEST_R")
print(f"[selected] BEST_R={best_r} (dev_em={best_em*100:.2f}%)", file=sys.stderr)
print(best_r)
PY
)
fi

echo "=== Final 5-seed 4-bit QLoRA (BEST_R=$BEST_R): hi-IN & en-US ==="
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
