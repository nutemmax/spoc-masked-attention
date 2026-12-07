#!/bin/bash
#SBATCH --output=logs/grids/kappa0p2-new/teacher_grids_%A_%a.out
#SBATCH --error=logs/grids/kappa0p2-new/teacher_grids_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --partition=academic

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PROJECT_DIR/slurm/environment.sh"

mkdir -p logs/kappa0p2/d175-200 logs/grids/kappa0p2-new

if [ "$#" -gt 0 ] || [ -n "${CONFIG_DIR:-}" ] || [ -n "${CONFIG_GLOB:-}" ]; then
  CONFIG_PATTERNS=("${2:-${CONFIG_GLOB:-*.yaml}}")
else
  CONFIG_PATTERNS=("*_d175_r35_rstar35_scaled_lambda0p05.yaml" "*_d200_r40_rstar40_scaled_lambda0p05.yaml")
fi
CONFIG_DIR="${1:-${CONFIG_DIR:-configs/teacher_attention}}"

if [ ! -d "$CONFIG_DIR" ]; then
  echo "Config directory does not exist: $CONFIG_DIR"
  exit 1
fi

CONFIGS=()
while IFS= read -r -d '' config; do
  for pattern in "${CONFIG_PATTERNS[@]}"; do
    if [[ "${config##*/}" == $pattern ]]; then
      CONFIGS+=("$config")
      break
    fi
  done
done < <(find "$CONFIG_DIR" -maxdepth 2 -type f -name '*.yaml' -print0)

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
