#!/bin/bash
# Exploratory search for new chart and lab items (src.features.discover) on Izar.
#   sbatch --job-name=discover slurm/discover.sbatch [discover options]
#SBATCH --account=master
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=data/logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID} on $(hostname), commit $(git rev-parse --short HEAD) (+ local changes: $(git status --porcelain | wc -l) files)"
.venv/bin/python -m src.features.discover --mimic-dir data/raw/mimiciv/3.1 \
    --data data/processed/full --out data/results/discovery "$@"
