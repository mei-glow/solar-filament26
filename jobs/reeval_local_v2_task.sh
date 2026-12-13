#!/bin/bash
# Usage: bash jobs/reeval_local_v2.sbatch TASK_ID   (0..24 = method*5 + seed index)
# Normally launched several-per-GPU by jobs/reeval_local_v2_pack.sbatch.
# Re-score the locally trained baselines (yolov8l, fullres_unet, edgeattnet, maskrcnn_consensus,
# detr_crop_unet; 5 seeds each) with evaluator v2 from existing checkpoints. No training.
# Val sweep -> frozen config -> test, exactly as the original run scripts. Old results are moved to
# outputs/results_eval_v1/ before re-scoring. Resumable: a run whose test_best.json already has
# legacy_global_pq (a v2-only field) is skipped.
set -euo pipefail
P=/mnt/users/24mai.tp/ml26; cd $P
source /mnt/users/24mai.tp/.venv/bin/activate
PY=/mnt/users/24mai.tp/.venv/bin/python
export PYTHONPATH=$P/src:$P OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/mnt/users/24mai.tp/datasets/magfilo; ART=$P/outputs; MAN=$P/splits/magfilo_v1/manifest.csv

METHODS=(yolov8l fullres_unet edgeattnet maskrcnn_consensus detr_crop_unet)
SEEDS=(3020 3021 3022 3023 3024)
T=${1:?task id}; M=${METHODS[$((T / 5))]}; S=${SEEDS[$((T % 5))]}
if [[ $M == yolov8l ]]; then NAME=magfilo_v1_yolov8l_s$S; else NAME=baseline_magfilo_v1_${M}_s$S; fi
OUT=$ART/results/$NAME; OLD=$ART/results_eval_v1/$NAME
echo "[$(date -u +%FT%T)] $M seed $S -> $OUT"

if [[ -s $OUT/test_best.json ]] && grep -q legacy_global_pq $OUT/test_best.json; then
  echo "already v2; skip"; exit 0
fi
mkdir -p $ART/results_eval_v1
if [[ -d $OUT && ! -e $OLD ]]; then mv $OUT $OLD; else rm -rf $OUT; fi
mkdir -p $OUT

run_split() {  # $1 = val|test
  local extra=(); [[ $1 == test ]] && extra=(--frozen-config $OUT/val_best.json)
  case $M in
    yolov8l)
      $PY baselines/eval_yolo_pq.py --checkpoint $ART/runs/$NAME/weights/best.pt --manifest $MAN --split $1 \
        --data-root $DATA --artifact-root $ART --device ${DEV:-0} --output-dir $OUT "${extra[@]}";;
    fullres_unet|edgeattnet)
      $PY baselines/semantic_fullres.py eval --model $M --data-root $DATA --manifest $MAN --artifact-root $ART \
        --seed $S --device ${DEV:-0} --split $1 "${extra[@]}";;
    maskrcnn_consensus)
      $PY baselines/maskrcnn_consensus.py eval --data-root $DATA --manifest $MAN --artifact-root $ART \
        --seed $S --device ${DEV:-0} --split $1 "${extra[@]}";;
    detr_crop_unet)
      $PY baselines/detr_crop_unet.py eval --data-root $DATA --manifest $MAN --artifact-root $ART \
        --seed $S --device ${DEV:-0} --detector $ART/runs/magfilo_v1_detr_crop_unet_detector_s$S/weights/best.pt \
        --split $1 "${extra[@]}";;
  esac
}
run_split val
run_split test
grep -q legacy_global_pq $OUT/test_best.json && echo "[$(date -u +%FT%T)] DONE $M $S"
