#!/usr/bin/env bash
#SBATCH --job-name=ml26-resumable
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
set -euo pipefail
METHOD="${METHOD:?Missing METHOD}"
SEED="$((3020 + SLURM_ARRAY_TASK_ID))"
PROJECT_ROOT="${PROJECT_ROOT:-${HOME}/ml26}"
DATA_ROOT="${DATA_ROOT:-${HOME}/datasets/magfilo_v1}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${PROJECT_ROOT}/outputs}"
VENV_PATH="${VENV_PATH:-${HOME}/.venv-mmdet}"
export PROJECT_ROOT DATA_ROOT ARTIFACT_ROOT VENV_PATH
export PYTHON="${VENV_PATH}/bin/python"
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}"
export ML26_CHUNKED_RESUME=1
export MMDET_BATCH_SIZE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "${PROJECT_ROOT}"
source "${VENV_PATH}/bin/activate"
mkdir -p "${ARTIFACT_ROOT}/logs"
log="${ARTIFACT_ROOT}/logs/cecs_${METHOD}_s${SEED}.log"
echo "[$(date --iso-8601=seconds)] START CHUNK method=${METHOD} seed=${SEED} job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID}" | tee -a "${log}"
# Finish well BEFORE Slurm's 12-hour deadline; persist full periodic checkpoints.
# GNU timeout status 124 means this chunk's timebox expired (not a failed model).
set +e
timeout --signal=TERM --kill-after=60s 675m \
  bash "${PROJECT_ROOT}/scripts/run_cecs_method_seed.sh" "${METHOD}" "${SEED}" 0 \
  2>&1 | tee -a "${log}"
status="${PIPESTATUS[0]}"
set -e
if [[ "${status}" -eq 124 ]]; then
  ckpt="${ARTIFACT_ROOT}/baseline_work/magfilo_v1/${METHOD}/seed${SEED}/last_checkpoint"
  if [[ ! -s "${ckpt}" && ! -s "${ARTIFACT_ROOT}/results/baseline_magfilo_v1_${METHOD}_s${SEED}/test_best.json" ]]; then
    echo "ERROR: timebox elapsed but no resumable checkpoint available: ${ckpt}" | tee -a "${log}"
    exit 1
  fi
  echo "CHUNK PAUSED method=${METHOD} seed=${SEED} (resume in next job)" | tee -a "${log}"
  exit 0
fi
echo "CHUNK EXIT method=${METHOD} seed=${SEED} status=${status}" | tee -a "${log}"
exit "${status}"
