#!/bin/bash
#SBATCH --job-name=rescore-v2
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
# Re-score every MMDetection baseline with evaluator v2 (one-to-one matching, image-weighted).
# Inference runs once per checkpoint and is cached; later re-scoring is CPU-only. Resumable.
set -uo pipefail
P=/mnt/users/u24vylt/ml26; cd $P
PY=/mnt/users/u24vylt/.venv-mmdet/bin/python
export PYTHONPATH=$P/src:$P OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
DATA=/mnt/users/u24vylt/datasets/magfilo_v1; ART=$P/outputs
METHODS="${METHODS:-mask_rcnn cascade_mask_rcnn htc solov2 condinst queryinst mask2former}"
for m in $METHODS; do for s in 3020 3021 3022 3023 3024; do
  W=$ART/baseline_work/magfilo_v1/$m/seed$s; OUT=$ART/results_v2/baseline_magfilo_v1_${m}_s$s; C=$ART/prediction_cache/$m/seed$s
  [[ -s $OUT/test_best.json ]] && { echo "skip $m $s"; continue; }
  CK=$(cat $W/best_checkpoint); [[ $CK = /* ]] || CK=$W/$CK
  echo "[$(date -u +%FT%T)] $m $s"
  $PY baselines/eval_mmdet_pq.py --config $W/adapted_config.py --checkpoint $CK --manifest splits/magfilo_v1/manifest.csv \
     --split val --data-root $DATA --artifact-root $ART --device cuda:0 --output-dir $OUT --prediction-cache $C/val.pkl.gz 2>&1 | grep -v -i warn | tail -4 || echo "FAILED val $m $s"
  $PY baselines/eval_mmdet_pq.py --config $W/adapted_config.py --checkpoint $CK --manifest splits/magfilo_v1/manifest.csv \
     --split test --data-root $DATA --artifact-root $ART --device cuda:0 --output-dir $OUT --prediction-cache $C/test.pkl.gz \
     --frozen-config $OUT/val_best.json 2>&1 | grep -v -i warn | tail -3 || echo "FAILED test $m $s"
done; done
echo "ALL DONE"
