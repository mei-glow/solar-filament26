#!/bin/bash
#SBATCH --job-name=ssh-dump
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%j.out
# SSH: dump frozen detector detections + features + one-to-one labels.
# JOBS="method:seed:prefix:score_thr:max_per_img ..." (empty thr/max = config default)
set -uo pipefail
P=/mnt/users/u24vylt/ml26; cd $P
PY=/mnt/users/u24vylt/.venv-mmdet/bin/python
export PYTHONPATH=$P/src:$P OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for job in ${JOBS:-mask_rcnn:3020:cand::}; do
  IFS=: read M S PFX THR MAX <<< "$job"
  W=$P/outputs/baseline_work/magfilo_v1/$M/seed$S
  CK=$(cat $W/best_checkpoint); [[ $CK = /* ]] || CK=$W/$CK
  EXTRA=""; [[ -n $THR ]] && EXTRA="$EXTRA --score-thr $THR"; [[ -n $MAX ]] && EXTRA="$EXTRA --max-per-img $MAX"
  for split in ${SPLITS:-val train}; do
    O=$P/outputs/ssh/$M/seed$S/${PFX}_$split.pkl.gz
    [[ -s $O ]] && { echo "skip $M $S $PFX $split"; continue; }
    $PY scripts/ssh/dump_candidates.py --config $W/adapted_config.py --checkpoint $CK --split $split $EXTRA \
       --data-root /mnt/users/u24vylt/datasets/magfilo_v1 --artifact-root $P/outputs --output $O 2>&1 | grep -v -i warn | grep -v "dump .*it/s\]$" || echo "FAILED $M $S $PFX $split"
  done
done
echo "DONE ssh-dump"
