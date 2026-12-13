#!/bin/bash
#SBATCH --job-name=maskrcnn-eval3020
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -euo pipefail

export PROJECT_ROOT="$HOME/ml26"
export DATA_ROOT="$HOME/datasets/magfilo_v1"
export ARTIFACT_ROOT="$HOME/ml26/outputs"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"

PY="$HOME/.venv-mmdet/bin/python"
WORK="$ARTIFACT_ROOT/baseline_work/magfilo_v1/mask_rcnn/seed3020"
OUT="$ARTIFACT_ROOT/results/baseline_magfilo_v1_mask_rcnn_s3020"

cd "$PROJECT_ROOT"
test -s "$WORK/best.pth"

COMMON=(
  --config "$WORK/adapted_config.py"
  --checkpoint "$WORK/best.pth"
  --manifest "$PROJECT_ROOT/splits/magfilo_v1/manifest.csv"
  --data-root "$DATA_ROOT"
  --artifact-root "$ARTIFACT_ROOT"
  --device cuda:0
  --output-dir "$OUT"
)

if [[ ! -s "$OUT/val_best.json" ]]; then
  srun "$PY" baselines/eval_mmdet_pq.py "${COMMON[@]}" --split val
fi

if [[ ! -s "$OUT/test_best.json" ]]; then
  srun "$PY" baselines/eval_mmdet_pq.py "${COMMON[@]}" \
    --split test --frozen-config "$OUT/val_best.json"
fi

echo "Mask R-CNN evaluation completed"
