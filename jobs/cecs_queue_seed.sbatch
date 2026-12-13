#!/bin/bash
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
set -euo pipefail
METHOD="${METHOD:?}"
SEED="${SEED:?}"
source "$VENV_PATH/bin/activate"
export PYTHON="$VENV_PATH/bin/python"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"
cd "$PROJECT_ROOT"
OUT="$ARTIFACT_ROOT/results/baseline_magfilo_v1_${METHOD}_s${SEED}"
if [[ -s "$OUT/test_best.json" ]]; then
  echo "ALREADY DONE $METHOD $SEED"
  exit 0
fi
if (( SEED > 3020 )); then
  PREV=$((SEED-1))
  PREV_FILE="$ARTIFACT_ROOT/results/baseline_magfilo_v1_${METHOD}_s${PREV}/test_best.json"
  if [[ ! -s "$PREV_FILE" ]]; then
    echo "SKIPPED $METHOD $SEED: previous seed $PREV has no final test result"
    exit 0
  fi
fi
export MMDET_BATCH_SIZE=1 UNETPP_BATCH=1 UNETPP_WORKERS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
bash scripts/run_cecs_method_seed.sh "$METHOD" "$SEED" 0 2>&1 | tee -a "$ARTIFACT_ROOT/logs/cecs_${METHOD}_s${SEED}.log"
echo "DONE $METHOD $SEED"
