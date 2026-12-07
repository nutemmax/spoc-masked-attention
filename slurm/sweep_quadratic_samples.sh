#!/bin/bash
#SBATCH --job-name=d175-200-k0p2-teacher-ntrain
#SBATCH --output=logs/kappa0p2/d175-200/teacher_ntrain_%A_%a.out
#SBATCH --error=logs/kappa0p2/d175-200/teacher_ntrain_%A_%a.err
#SBATCH --partition=academic
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mail-type=FAIL
#SBATCH --mem=22G
#SBATCH --array=0-41%30 # %30 

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PROJECT_DIR/slurm/environment.sh"
CONFIG_PATH="${1:?Usage: bash slurm/sweep_quadratic_samples.sh CONFIG.yaml}"


# ====== READ CONFIG INFO ======
ITERS=$("$PYTHON" - "$CONFIG_PATH" <<'PY'
import sys
import yaml
with open(sys.argv[1], "r") as f:
    config = yaml.safe_load(f)
print(config["training"]["n_steps"])
PY
)

MASKING_STRATEGY=$("$PYTHON" - "$CONFIG_PATH" <<'PY'
import sys
import yaml
with open(sys.argv[1], "r") as f:
    config = yaml.safe_load(f)
print(config["data"]["masking_strategy"])
PY
)

TEACHER_INIT=$("$PYTHON" - "$CONFIG_PATH" <<'PY'
import sys
import yaml
with open(sys.argv[1], "r") as f:
    config = yaml.safe_load(f)
print(config["teacher"]["init"])
PY
)

R_STAR=$("$PYTHON" - "$CONFIG_PATH" <<'PY'
import sys
import yaml
with open(sys.argv[1], "r") as f:
    config = yaml.safe_load(f)
r_star = config["teacher"]["r_star"]
print("d" if r_star is None else r_star)
PY
)

BETA_STAR=$("$PYTHON" - "$CONFIG_PATH" <<'PY'
import sys
import yaml
with open(sys.argv[1], "r") as f:
    config = yaml.safe_load(f)
print(config["teacher"]["beta_star"])
PY
)

KAPPA_STAR=$("$PYTHON" - "$CONFIG_PATH" <<'PY'
import sys
import yaml
with open(sys.argv[1], "r") as f:
    config = yaml.safe_load(f)
d = int(config["data"]["d"])
r_star = config["teacher"]["r_star"]
r_star = d if r_star is None or r_star == "d" else int(r_star)
print(f"{r_star / d:.6g}".replace(".", "p"))
PY
)

# ====== CONFIG ======
CONFIG_NAME=$(basename "$CONFIG_PATH" .yaml)
SWEEP_TIMESTAMP=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}}
SEED=${SEED:-42}

SWEEP_DIR_REL="${SAVE_ROOT:-results/teacher-attention/iter_${ITERS}/kappa_star_${KAPPA_STAR}/${CONFIG_NAME}/${CONFIG_NAME}_seed_${SEED}_${SWEEP_TIMESTAMP}}"
NTRAIN_CSV="${NTRAIN_CSV:-10,20,30,40,50,60,70,80,90,100,125,150,175,200,250,300,400,500,750,1000,1250,1500,1750,2000,2500,3000,3500,4000,5000,6000,7000,7500,8000,9000,10000,12500,15000,20000,25000,30000,40000,50000}"

# ====== SELECT VALUE ======
IFS=',' read -ra NTRAINS <<< "$NTRAIN_CSV"
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}

if ! [[ "$TASK_ID" =~ ^[0-9]+$ ]] || [ "$TASK_ID" -ge "${#NTRAINS[@]}" ]; then
  echo "Invalid TASK_ID=$TASK_ID"
  exit 1
fi

NTRAIN=${NTRAINS[$TASK_ID]}

echo "Running teacher-attention n_train sweep"
echo "Config:       $CONFIG_PATH"
echo "Config name:  $CONFIG_NAME"
echo "Teacher init: $TEACHER_INIT"
echo "r_star:       $R_STAR"
echo "beta_star:    $BETA_STAR"
echo "n_train:      $NTRAIN"
echo "seed:         $SEED"
echo "task:         $TASK_ID"
echo "Saving under: $SWEEP_DIR_REL"

# ====== RUN ======
"$PYTHON" -u scripts/run_teacher_attention_experiment.py \
  --config "$CONFIG_PATH" \
  --n-train "$NTRAIN" \
  --seed "$SEED" \
  --save-root "$SWEEP_DIR_REL"
