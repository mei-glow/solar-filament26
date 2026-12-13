#!/usr/bin/env bash
# CECS Server 1 only. Run: bash setup_ml26_resumable.sh prepare
#                     bash setup_ml26_resumable.sh submit
set -euo pipefail
ACTION="${1:-help}"
PROJECT_ROOT="${HOME}/ml26"
DATA_ROOT="${HOME}/datasets/magfilo_v1"
ARTIFACT_ROOT="${PROJECT_ROOT}/outputs"
VENV_PATH="${HOME}/.venv-mmdet"
ARCHIVE="${ARTIFACT_ROOT}/rescue/pre_resumable_20261128"
RECORD="${ARTIFACT_ROOT}/rescue/resumable_jobids.tsv"

if [[ ! -d "${PROJECT_ROOT}/jobs" || ! -f "${PROJECT_ROOT}/baselines/mmdet_adapter.py" ]]; then
  echo "ERROR: run on CECS Server 1, with repo at ${PROJECT_ROOT}" >&2; exit 2
fi
if [[ ! -x "${VENV_PATH}/bin/python" ]]; then
  echo "ERROR: missing ${VENV_PATH}/bin/python" >&2; exit 2
fi
cd "${PROJECT_ROOT}"

prepare() {
  if [[ -e "${RECORD}" ]]; then
    echo "Submission already recorded in ${RECORD}; refusing to alter running experiment." >&2
    exit 2
  fi
  local active
  active="$(squeue -h -u "${USER}" -o '%j' | grep -E '^ml26-(mask2former|condinst)' || true)"
  if [[ -n "${active}" ]]; then
    echo "ERROR: active jobs for these models: ${active}" >&2
    echo "Do not patch training files while a job is active. Check squeue first." >&2
    exit 2
  fi
  "${VENV_PATH}/bin/python" - <<'PY'
from pathlib import Path
from datetime import datetime
import py_compile

root = Path.home() / "ml26"
a = root / "baselines/mmdet_adapter.py"
b = root / "scripts/run_mmdet_seed.sh"
sa, sb = a.read_text(), b.read_text()

if 'ML26_CHUNKED_RESUME' not in sa:
    def replace_once(text, old, new, path):
        if text.count(old) != 1:
            raise RuntimeError(f"Unexpected source shape in {path}: {old!r}")
        return text.replace(old, new, 1)

    sa = replace_once(sa, "import argparse\n", "import argparse\nimport os\n", a)
    sa = replace_once(
        sa,
        "    cfg.resume = args.resume\n",
        "    chunked = (os.environ.get('ML26_CHUNKED_RESUME') == '1' "
        "and cfg.model.get('type') in {'CondInst', 'Mask2Former'})\n"
        "    cfg.resume = args.resume or (chunked and (args.work_dir / 'last_checkpoint').is_file())\n",
        a,
    )
    sa = replace_once(
        sa,
        "    checkpoint_hook.save_param_scheduler = False\n",
        "    checkpoint_hook.save_param_scheduler = False\n"
        "    if chunked:\n"
        "        # Save full optimizer + scheduler state for iteration resume.\n"
        "        checkpoint_hook.interval = 5000\n"
        "        checkpoint_hook.max_keep_ckpts = 2\n"
        "        checkpoint_hook.save_last = True\n"
        "        checkpoint_hook.save_optimizer = True\n"
        "        checkpoint_hook.save_param_scheduler = True\n",
        a,
    )
    sa = sa.replace(
        "best-only checkpoint retention",
        "best-checkpoint selection with optional resumable periodic checkpoints",
    )

if 'ML26_CHUNKED_RESUME' not in sb:
    old = '"${PYTHON}" "${PROJECT_ROOT}/baselines/mmdet_adapter.py" --config "${UPSTREAM}/${CONFIG}" \\\n'
    sb = sb.replace(
        old,
        'if [[ "${ML26_CHUNKED_RESUME:-0}" == "1" && -s "${WORK}/best_checkpoint" ]]; then\n'
        '  echo "[${MODEL} seed ${SEED}] training already complete; resuming evaluation"\n'
        'else\n' + old,
        1,
    ) if sb.count(old) == 1 else sb
    # The training invocation ends at the --batch-size line, NOT the evaluator line.
    end = '  --image-root "${IMAGE_ROOT}" --work-dir "${WORK}" --seed "${SEED}" --batch-size "${MMDET_BATCH_SIZE}"\n'
    if sb.count(end) != 1 or 'training already complete; resuming evaluation' not in sb:
        raise RuntimeError('Unexpected run_mmdet_seed.sh structure; not applying unsafe edit')
    sb = sb.replace(end, end + 'fi\n', 1)

if 'cfg.model.panoptic_head.loss_cls.class_weight = [1.0, 0.1]' not in sa:
    raise RuntimeError('Mask2Former class_weight fix not found; apply/test it before resuming')
if 'ML26_CHUNKED_RESUME' not in sa or 'ML26_CHUNKED_RESUME' not in sb:
    raise RuntimeError('Chunked resume patch missing')

stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
if a.read_text() != sa:
    (a.parent / f'{a.name}.backup_{stamp}').write_text(a.read_text())
    a.write_text(sa)
if b.read_text() != sb:
    (b.parent / f'{b.name}.backup_{stamp}').write_text(b.read_text())
    b.write_text(sb)
py_compile.compile(str(a), doraise=True)
print('PASS: adapter syntax, resumable optimizer/scheduler, class weights')
print('PASS: evaluator-only retry guard')
PY
  bash -n scripts/run_mmdet_seed.sh
  mkdir -p jobs slurm_logs "${ARCHIVE}"
  cat > jobs/cecs_resumable.sbatch <<'SBATCH'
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
SBATCH
  bash -n jobs/cecs_resumable.sbatch

  # The old CondInst snapshots have weights but no optimizer/scheduler state.
  # Preserve all old files rather than misrepresent warm-starting as exact resume.
  if [[ ! -f "${ARCHIVE}/.archived" ]]; then
    for method in condinst mask2former; do
      mkdir -p "${ARCHIVE}/${method}"
      for seed in 3020 3021 3022 3023 3024; do
        old="${ARTIFACT_ROOT}/baseline_work/magfilo_v1/${method}/seed${seed}"
        if [[ -d "${old}" ]]; then
          [[ ! -e "${ARCHIVE}/${method}/seed${seed}" ]] || {
            echo "Refusing to overwrite archive ${ARCHIVE}/${method}/seed${seed}" >&2
            exit 2
          }
          mv "${old}" "${ARCHIVE}/${method}/seed${seed}"
          echo "Archived old ${method} seed${seed}"
        fi
      done
    done
    touch "${ARCHIVE}/.archived"
  fi
  echo "Prepared. Old checkpoints: ${ARCHIVE}"
  echo "Check disk usage: df -h ${ARTIFACT_ROOT}"
  echo "NEXT: bash setup_ml26_resumable.sh submit"
}

submit_chain() {
  local model="$1" waves="$2" prev="" jobid="" wave
  for ((wave=1;wave<=waves;wave++)); do
    local -a args=(
      --parsable
      --job-name="ml26-${model}-resume"
      --array=0-4%2
      --cpus-per-task=4 --mem=16G --time=12:00:00
      --output='slurm_logs/%x-%A_%a.out'
      --export="ALL,METHOD=${model},ML26_CHUNKED_RESUME=1,PROJECT_ROOT=${PROJECT_ROOT},DATA_ROOT=${DATA_ROOT},ARTIFACT_ROOT=${ARTIFACT_ROOT},VENV_PATH=${VENV_PATH}"
    )
    if [[ -n "${prev}" ]]; then args+=("--dependency=afterok:${prev}"); fi
    jobid="$(sbatch "${args[@]}" jobs/cecs_resumable.sbatch)"
    jobid="${jobid%%;*}"
    [[ "${jobid}" =~ ^[0-9]+$ ]] || { echo "Bad sbatch job ID: ${jobid}" >&2; exit 2; }
    printf '%s\t%s\t%s\n' "${model}" "${wave}" "${jobid}" | tee -a "${RECORD}" >&2
    prev="${jobid}"
  done
  printf '%s' "${prev}"
}

submit() {
  [[ -f "${ARCHIVE}/.archived" ]] || { echo "Run prepare first" >&2; exit 2; }
  [[ ! -e "${RECORD}" ]] || { echo "Already submitted or partial submit: ${RECORD}" >&2; cat "${RECORD}"; exit 2; }
  mkdir -p "$(dirname "${RECORD}")" slurm_logs
  # 6 × 675m = 67.5h allowed training per Mask2Former seed;
  # 4 × 675m = 45h per CondInst seed, including validation and final PQ eval.
  local m2_last cond_last summary
  m2_last="$(submit_chain mask2former 6)"
  cond_last="$(submit_chain condinst 4)"
  summary="$(sbatch --parsable --dependency="afterany:${m2_last}:${cond_last}" \
    --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},ARTIFACT_ROOT=${ARTIFACT_ROOT},VENV_PATH=${VENV_PATH}" \
    jobs/cecs_summary.sbatch)"
  summary="${summary%%;*}"
  printf 'summary\t1\t%s\n' "${summary}" | tee -a "${RECORD}"
  echo "Submitted chained jobs. Tracking IDs saved to ${RECORD}"
  squeue --me -o '%.18i %.28j %.2t %.10M %R'
}

case "${ACTION}" in
  prepare) prepare ;;
  submit) submit ;;
  all) prepare; submit ;;
  *) echo "Usage: bash setup_ml26_resumable.sh prepare | submit | all"; exit 2 ;;
esac
