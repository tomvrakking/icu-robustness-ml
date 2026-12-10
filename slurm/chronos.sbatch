#!/bin/bash
# Runs a command in .venv-chronos on an Izar GPU (Chronos-3 features).
#   sbatch --job-name=NAME slurm/chronos.sbatch python -m src.models.train --features chronos ...
# Setup once: requirements-chronos.txt. The model is read from the Hugging Face cache, offline.
#SBATCH --account=master
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --time=48:00:00
#SBATCH --output=data/logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load gcc python  # Python 3.10 of .venv-chronos
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
echo "job ${SLURM_JOB_ID} on $(hostname), commit $(git rev-parse --short HEAD) (+ local changes: $(git status --porcelain | wc -l) files)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
source .venv-chronos/bin/activate
"$@"
