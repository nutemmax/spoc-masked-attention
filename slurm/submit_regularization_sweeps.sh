#!/bin/bash
#SBATCH --output=logs/grids/kappa_0p4/d25-50_kappa0p4_teacher_%A_%a.out
#SBATCH --error=logs/grids/kappa_0p4/d25-50_kappa0p4_teacher_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --partition=academic

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PROJECT_DIR/slurm/environment.sh"

mkdir -p logs/test-lambda-scaling-maskrandom-kappa0p4 logs/grids/kappa_0p4

if [ "$#" -gt 0 ] || [ -n "${CONFIG_DIR:-}" ] || [ -n "${CONFIG_GLOB:-}" ]; then
  CONFIG_PATTERNS=("${2:-${CONFIG_GLOB:-*.yaml}}")
else
  CONFIG_PATTERNS=("random_d25_r10_rstar10_scaled_lambda0p025.yaml" "random_d25_r10_rstar10_scaled_lambda0p05.yaml" "random_d50_r20_rstar20_scaled_lambda0p025.yaml" "random_d50_r20_rstar20_scaled_lambda0p05.yaml")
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
  sbatch --chdir="$PROJECT_DIR" "slurm/sweep_regularization.sh" "$config"
done
