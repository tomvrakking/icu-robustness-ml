#!/bin/bash
# Runs src.run_all on Izar (the GPU is not used but the partition needs one).
#   sbatch --job-name=full slurm/run_all.sbatch full [run_all options]
#SBATCH --account=master
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --time=48:00:00
#SBATCH --output=data/logs/%x_%j.out

set -euo pipefail
NAME="$1"; shift
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID} on $(hostname), commit $(git rev-parse --short HEAD) (+ local changes: $(git status --porcelain | wc -l) files)"
.venv/bin/python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name "${NAME}" "$@"
