#!/bin/bash
#SBATCH --job-name=teacher_attn
#SBATCH --output=logs/indiv/teacher_attn_%j.out
#SBATCH --error=logs/indiv/teacher_attn_%j.err
#SBATCH --partition=academic
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --mail-type=FAIL

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PROJECT_DIR/slurm/environment.sh"

CONFIG_PATH="${1:-${CONFIG_PATH:-configs/default-teacher-attention-maskrandom_lambda_scaling.yaml}}"
NTRAIN=${NTRAIN:-1000}
SEED=${SEED:-42}

CONFIG_NAME=$(basename "$CONFIG_PATH" .yaml)
SAVE_ROOT="${SAVE_ROOT:-results/teacher-attention/individual/${CONFIG_NAME}_ntrain_${NTRAIN}_seed_${SEED}}"

echo "Running teacher-attention experiment"
echo "Config:      $CONFIG_PATH"
echo "n_train:     $NTRAIN"
echo "seed:        $SEED"
echo "save_root:   $SAVE_ROOT"

"$PYTHON" -u scripts/run_teacher_attention_experiment.py \
  --config "$CONFIG_PATH" \
  --n-train "$NTRAIN" \
  --seed "$SEED" \
  --save-root "$SAVE_ROOT"
