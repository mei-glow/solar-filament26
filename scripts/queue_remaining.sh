#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/ml26"
export PROJECT_ROOT="$PWD"
export DATA_ROOT="$HOME/datasets/magfilo_v1"
export ARTIFACT_ROOT="$PROJECT_ROOT/outputs"
export VENV_PATH="$HOME/.venv-mmdet"
mkdir -p "$PROJECT_ROOT/slurm_logs" "$ARTIFACT_ROOT/logs"
test -x "$VENV_PATH/bin/python"
test -s splits/magfilo_v1/manifest.csv
grep -Fq 'cache[file_name] = encoded' baselines/eval_mmdet_pq.py || { echo 'RLE evaluator patch missing'; exit 1; }
LOG="$ARTIFACT_ROOT/queue_5baselines_20261125.tsv"
if [[ -e "$LOG" ]]; then
  echo "Queue log already exists: $LOG (not resubmitting)"
  cat "$LOG"
  exit 1
fi

cat > jobs/cecs_queue_seed.sbatch <<'EOF'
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
EOF

ready() { test -s "$ARTIFACT_ROOT/results/baseline_magfilo_v1_${1}_s${2}/test_best.json"; }
active_mask() {
  squeue -h -u "$USER" -o '%A|%j' | awk -F'|' -v s="$1" \
    '($2=="mask-s" s || $2=="ml26-mask-s" s) {print $1; exit}'
}
old_mask() {
  sacct -n -X -u "$USER" -o JobName%60 | sed 's/ *$//' | \
    grep -Eq "^(mask-s${1}|ml26-mask-s${1})$"
}
submit() {
  local method="$1" seed="$2" prior="$3" limit="$4" mode="$5" template="$6"
  local args=()
  [[ -n "$prior" ]] && args+=(--dependency="${mode}:${prior}")
  local name="q-${method}-s${seed}"
  [[ "$method" == mask_rcnn ]] && name="mask-s${seed}"
  local reply id
  reply="$(sbatch --parsable "${args[@]}" --job-name="$name" --array=0 \
    --gres=gpu:1 --cpus-per-task=4 --mem=16G --time="$limit" \
    --export="ALL,METHOD=$method,SEED=$seed,SINGLE_SEED=$seed,SEEDS_PER_GPU=1,PROJECT_ROOT=$PROJECT_ROOT,DATA_ROOT=$DATA_ROOT,ARTIFACT_ROOT=$ARTIFACT_ROOT,VENV_PATH=$VENV_PATH" \
    "$template")" || return 1
  id="${reply%%;*}"
  printf '%s\t%s\t%s\t%s\n' "$method" "$seed" "$id" "$prior" >> "$LOG"
  echo "QUEUED $method $seed: $id (after ${prior:-none})" >&2
  printf '%s' "$id"
}

# Preserve existing Mask R-CNN jobs; queue any missing 3023/3024.
MASK_LAST=""
for seed in 3022 3023 3024; do
  if ready mask_rcnn "$seed"; then
    MASK_LAST=""
  else
    existing="$(active_mask "$seed")"
    if [[ -n "$existing" ]]; then
      MASK_LAST="$existing"
    elif (( seed == 3022 )); then
      echo 'Mask R-CNN seed 3022 has no result and is no longer queued. Inspect before continuing.' >&2
      exit 1
    elif old_mask "$seed"; then
      echo "Mask R-CNN seed $seed was submitted before but is now missing/failed. Inspect before continuing." >&2
      exit 1
    elif [[ -n "$MASK_LAST" ]] || ready mask_rcnn "$((seed-1))"; then
      MASK_LAST="$(submit mask_rcnn "$seed" "$MASK_LAST" 08:00:00 afterok jobs/cecs_method.sbatch)"
    else
      echo "Cannot safely queue Mask R-CNN seed $seed: prior seed not ready" >&2
      exit 1
    fi
  fi
done

# Lane A: U-Net++ seeds 3021–3024; max 1 GPU at a time.
A=""
for seed in 3021 3022 3023 3024; do
  A="$(submit unetpp_watershed "$seed" "$A" 18:00:00 afterany jobs/cecs_queue_seed.sbatch)"
done

# Lane B: after Mask R-CNN chain, one pilot then remaining seeds per method.
B="$MASK_LAST"
for method in cascade_mask_rcnn htc solov2; do
  limit=12:00:00
  [[ "$method" == solov2 ]] && limit=08:00:00
  for seed in 3020 3021 3022 3023 3024; do
    B="$(submit "$method" "$seed" "$B" "$limit" afterany jobs/cecs_queue_seed.sbatch)"
  done
done

summary="$(sbatch --parsable --dependency="afterany:${A}:${B}" \
  --export="ALL,PROJECT_ROOT=$PROJECT_ROOT,ARTIFACT_ROOT=$ARTIFACT_ROOT,VENV_PATH=$VENV_PATH" \
  jobs/cecs_summary.sbatch)"
printf 'summary\t-\t%s\t%s,%s\n' "${summary%%;*}" "$A" "$B" >> "$LOG"
echo "=== ALL QUEUED ==="
cat "$LOG"
echo '=== ACTIVE / PENDING ==='
squeue --me -o '%.18i %.32j %.2t %.10M %R'
