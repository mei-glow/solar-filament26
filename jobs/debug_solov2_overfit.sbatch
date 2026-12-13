#!/bin/bash
#SBATCH --job-name=dbg-solov2-ovf
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
set -uo pipefail
cd /mnt/users/u24vylt/ml26
CFG=outputs/baseline_work/magfilo_v1/solov2/seed3020/adapted_config.py
PY=/mnt/users/u24vylt/.venv-mmdet/bin/python
nvidia-smi -L
echo "=== run A: real lr 6.25e-4, image idx 0"
$PY -I scripts/debug_solov2_overfit.py --config $CFG --index 0 --iters 600 --lr 6.25e-4 2>&1 | grep -v -i -E "warn|meshgrid|init_weights|^ *$|The value is the same|torch.Size"
echo "=== run B: lr 1e-2, image idx 0"
$PY -I scripts/debug_solov2_overfit.py --config $CFG --index 0 --iters 600 --lr 1e-2 2>&1 | grep -v -i -E "warn|meshgrid|init_weights|^ *$|The value is the same|torch.Size"
