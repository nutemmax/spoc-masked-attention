#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PROJECT_DIR/slurm/environment.sh"

SWEEP_ROOT="${1:-${SWEEP_ROOT:-$PROJECT_DIR/results/collective}}"
OUTPUT_ROOT="${2:-${OUTPUT_ROOT:-$PROJECT_DIR/results/analysis}}"

"$PYTHON" -u scripts/aggregate_teacher_attention_sweep.py --sweep-dir "$SWEEP_ROOT" --force
"$PYTHON" scripts/plot_teacher_recovery.py --root "$SWEEP_ROOT" --output-dir "$OUTPUT_ROOT/recovery"
"$PYTHON" scripts/plot_recovery_thresholds.py --root "$SWEEP_ROOT" --output-dir "$OUTPUT_ROOT/loss_crossings"
"$PYTHON" scripts/plot_generalization.py --root "$SWEEP_ROOT" --output-dir "$OUTPUT_ROOT/risk"
"$PYTHON" scripts/correlate_recovery_and_risk.py --root "$SWEEP_ROOT" --output-dir "$OUTPUT_ROOT/correlations"
