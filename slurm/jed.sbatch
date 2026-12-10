#!/bin/bash
# Runs any command of the project on Jed (CPU only, academic partition for students).
#   sbatch --job-name=full slurm/jed.sbatch python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full
# Half a node (36 cores, 240G), enough for the full build. Override at submit, e.g. --mem=480G.
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=240G
#SBATCH --time=72:00:00
#SBATCH --output=data/logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load gcc python
bash slurm/check_python.sh
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID} on $(hostname), commit $(git rev-parse --short HEAD) (+ local changes: $(git status --porcelain | wc -l) files)"
"$@"
