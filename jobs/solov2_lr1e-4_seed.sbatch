#!/bin/bash
#SBATCH --job-name=solov2-lr1e4
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x-%j.out
# SOLOv2 rerun with lr=1e-4 (DEVIATION from auto-scaled 6.25e-4, which collapses the mask head). SEED passed via --export.
set -uo pipefail
SEED="${SEED:?}"
export PROJECT_ROOT=/mnt/users/u24vylt/ml26 DATA_ROOT=/mnt/users/u24vylt/datasets/magfilo_v1
export ARTIFACT_ROOT=$PROJECT_ROOT/outputs VENV_PATH=/mnt/users/u24vylt/.venv-mmdet
source "$VENV_PATH/bin/activate"
export PYTHON="$VENV_PATH/bin/python" PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT"
export ML26_SOLOV2_LR=1e-4 MMDET_BATCH_SIZE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$PROJECT_ROOT"
OUT="$ARTIFACT_ROOT/results/baseline_magfilo_v1_solov2_s${SEED}"
if (( SEED > 3020 )) && [[ ! -s "$ARTIFACT_ROOT/results/baseline_magfilo_v1_solov2_s$((SEED-1))/test_best.json" ]]; then
  echo "SKIPPED solov2 $SEED: previous seed has no test result"; exit 0
fi
bash scripts/run_cecs_method_seed.sh solov2 "$SEED" 0 2>&1 | tee -a "$ARTIFACT_ROOT/logs/cecs_solov2_lr1e-4_s${SEED}.log"
echo "DONE solov2 $SEED"
