#!/bin/bash
#SBATCH --job-name=ml26-reeval-v2
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
# Run a list of re-evaluation tasks, WORKERS at a time, all on this job's single GPU.
# Usage: sbatch --export=ALL,TASKS="0 2 4",WORKERS=3 jobs/reeval_local_v2_pack.sbatch
set -uo pipefail
cd /mnt/users/24mai.tp/ml26; mkdir -p slurm_logs/reeval_v2
echo "GPU=$CUDA_VISIBLE_DEVICES tasks: $TASKS"
printf '%s\n' $TASKS | xargs -P ${WORKERS:-3} -I{} bash -c 'bash jobs/reeval_local_v2_task.sh {} > slurm_logs/reeval_v2/task_{}.log 2>&1; echo "task {} exit $?"'
echo ALL DONE
