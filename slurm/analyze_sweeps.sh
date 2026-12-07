#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PROJECT_DIR/slurm/environment.sh"

SWEEP_ROOT="${1:-${SWEEP_ROOT:-$PROJECT_DIR/results/collective}}"
OUTPUT_ROOT="${2:-${OUTPUT_ROOT:-$PROJECT_DIR/results/analysis}}"

"$PYTHON" -u scripts/aggregate_teacher_attention_sweep.py --sweep-dir "$SWEEP_ROOT" --force
"$PYTHON" scripts/plot_analysis.py --root "$SWEEP_ROOT" --output-dir "$OUTPUT_ROOT/recovery"
"$PYTHON" scripts/plot_loss_crossing_analysis.py --root "$SWEEP_ROOT" --output-dir "$OUTPUT_ROOT/loss_crossings"
"$PYTHON" scripts/plot_risk_analysis.py --root "$SWEEP_ROOT" --output-dir "$OUTPUT_ROOT/risk"
"$PYTHON" scripts/correlation_cosine_risk.py --root "$SWEEP_ROOT" --output-dir "$OUTPUT_ROOT/correlations"
