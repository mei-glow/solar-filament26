#!/bin/bash
#SBATCH --job-name=unetpp-eval3020
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -euo pipefail

export PROJECT_ROOT="$HOME/ml26"
export DATA_ROOT="$HOME/datasets/magfilo_v1"
export ARTIFACT_ROOT="$HOME/ml26/outputs"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"

source "$HOME/.venv-mmdet/bin/activate"
cd "$PROJECT_ROOT"

WORK="$ARTIFACT_ROOT/baseline_work/magfilo_v1/unetpp_watershed/seed3020"
RESULT="$ARTIFACT_ROOT/results/baseline_magfilo_v1_unetpp_watershed_s3020"

test -s "$WORK/best.pt"

run_eval() {
  python baselines/unetpp_watershed.py eval \
    --manifest "$PROJECT_ROOT/splits/magfilo_v1/manifest.csv" \
    --data-root "$DATA_ROOT" \
    --artifact-root "$ARTIFACT_ROOT" \
    --output-dir "$WORK" \
    --seed 3020 --device 0 \
    --batch 1 --workers 1 \
    --split "$1"
}

if [[ ! -s "$WORK/val_best.json" || ! -s "$WORK/val_pq.csv" ]]; then
  run_eval val
fi

if [[ ! -s "$WORK/test_best.json" || ! -s "$WORK/test_pq.csv" ]]; then
  run_eval test
fi

mkdir -p "$RESULT"
cp "$WORK/val_best.json" "$WORK/val_pq.csv" \
   "$WORK/test_best.json" "$WORK/test_pq.csv" "$RESULT/"

echo "Evaluation completed successfully: $RESULT"
