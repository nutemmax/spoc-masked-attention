#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_DIR"
exec "${PYTHON:-python}" "scripts/plot_teacher_recovery.py" \
  --root "${1:-results/collective}" \
  --output-dir "${2:-results/analysis}" "${@:3}"
