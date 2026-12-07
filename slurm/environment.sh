#!/usr/bin/env bash

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "$PROJECT_DIR"
PROJECT_DIR="$PWD"
export PROJECT_DIR

CLUSTER_MODULES="${CLUSTER_MODULES-gcc/13.2.0 python/3.11.7}"
if [ -n "$CLUSTER_MODULES" ] && type module >/dev/null 2>&1; then
  module purge
  read -ra SPOC_MODULES <<< "$CLUSTER_MODULES"
  module load "${SPOC_MODULES[@]}"
fi

VENV_DIR="${VENV_DIR:-${VIRTUAL_ENV:-$PROJECT_DIR/.venv}}"
if [ -f "$VENV_DIR/bin/activate" ]; then
  source "$VENV_DIR/bin/activate"
fi
PYTHON="${PYTHON:-python}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-${OMP_NUM_THREADS:-1}}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
