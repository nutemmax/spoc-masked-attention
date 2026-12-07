#!/bin/bash
#SBATCH --output=logs/grids/kappa_0p4/d25-50_kappa0p4_teacher_%A_%a.out
#SBATCH --error=logs/grids/kappa_0p4/d25-50_kappa0p4_teacher_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --partition=academic

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PROJECT_DIR/slurm/environment.sh"

mkdir -p logs/test-lambda-scaling-maskrandom-kappa0p4 logs/grids/kappa_0p4

CONFIG_DIR="${1:-${CONFIG_DIR:-configs/teacher_attention/tests-lambda-scaling_kappa0p4/d25-50}}"

if [ ! -d "$CONFIG_DIR" ]; then
  echo "Config directory does not exist: $CONFIG_DIR"
  exit 1
fi

shopt -s nullglob
CONFIGS=("$CONFIG_DIR"/*.yaml)

if [ "${#CONFIGS[@]}" -eq 0 ]; then
  echo "No yaml configs found in: $CONFIG_DIR"
  exit 1
fi

echo "Submitting teacher-attention n_train sweeps"
echo "Config dir: $CONFIG_DIR"
echo "Number of configs: ${#CONFIGS[@]}"

for config in "${CONFIGS[@]}"; do
  echo "Submitting n_train sweep for $config"
  sbatch --chdir="$PROJECT_DIR" "slurm/sweep_regularization.sh" "$config"
done
