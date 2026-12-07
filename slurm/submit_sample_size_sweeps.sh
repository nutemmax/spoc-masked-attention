#!/bin/bash
#SBATCH --output=logs/grids/kappa0p2-new/teacher_grids_%A_%a.out
#SBATCH --error=logs/grids/kappa0p2-new/teacher_grids_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --partition=academic

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PROJECT_DIR/slurm/environment.sh"

mkdir -p logs/kappa0p2/d175-200 logs/grids/kappa0p2-new

CONFIG_DIR="${1:-${CONFIG_DIR:-configs/teacher_attention/low-rank_kappa0p2_lambda0p05/d175-200}}"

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
  sbatch --chdir="$PROJECT_DIR" "slurm/sweep_quadratic_samples.sh" "$config"
done
