#!/bin/bash
# Compares the tuned models of full_run.sh with three variants, on the same 3 seeds:
#   allrows      every training row (no max_train_rows cap)
#   trajectory   + trend, threshold and index features (src.features.summary.TRAJECTORY)
#   both         both changes
# Needs data/processed/<name>, <name>_tuning/best.yaml and <name>_final/seed* from full_run.sh.
# On Jed, from the repo:
#   bash slurm/improve_run.sh [name]
# One array job (variant x seed: train lr/lightgbm/ebm, then robustness), then a summary per
# variant in data/results/<name>_improve/<variant>/ with the gain over the baseline seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
bash slurm/check_python.sh   # fail now, not inside a queued job

MODELS="lr lightgbm ebm"
SEEDS=(0 1 2)
VARIANTS=(allrows trajectory both)

flags() {
    case $1 in
        allrows)    echo "--max-train-rows all" ;;
        trajectory) echo "--trajectory" ;;
        both)       echo "--max-train-rows all --trajectory" ;;
        *) echo "unknown variant $1" >&2; exit 1 ;;
    esac
}

stage() {
    local name=$2 d=data/processed/$2 r=data/results/$2
    case $1 in
        train)
            local i=${SLURM_ARRAY_TASK_ID:?run as an array job}
            local v=${VARIANTS[$((i / ${#SEEDS[@]}))]} s=${SEEDS[$((i % ${#SEEDS[@]}))]}
            local out=${r}_improve/$v/seed$s
            echo "variant $v, seed $s"
            python -m src.models.train --data "$d" --models $MODELS --seed "$s" $(flags "$v") \
                --config "${r}_tuning/best.yaml" --out "$out"
            python -m src.evaluation.robustness --data "$d" --results "$out" ;;
        summary)
            local base
            base=$(printf "${r}_final/seed%s " "${SEEDS[@]}")
            for v in "${VARIANTS[@]}"; do
                echo "=== $v (gain = mean over seeds minus the mean of the baseline seeds)"
                python -m src.evaluation.seeds --runs $(printf "${r}_improve/$v/seed%s " "${SEEDS[@]}") \
                    --before $base --out "${r}_improve/$v"
            done ;;
        *) echo "unknown stage $1"; exit 1 ;;
    esac
}

if [ "${1:-}" = "stage" ]; then
    stage "$2" "$3"
    exit
fi

NAME=${1:-full}
for f in "data/processed/$NAME/hourly.parquet" "data/results/${NAME}_tuning/best.yaml"; do
    [ -e "$f" ] || { echo "missing $f: run slurm/full_run.sh $NAME first"; exit 1; }
done
mkdir -p data/logs
n=$(( ${#VARIANTS[@]} * ${#SEEDS[@]} - 1 ))
id=$(sbatch --parsable --array=0-$n --job-name="${NAME}_improve" \
    slurm/jed.sbatch bash slurm/improve_run.sh stage train "$NAME")
id=${id%%;*}
echo "train: array job $id (${VARIANTS[*]} x seeds ${SEEDS[*]})"
sid=$(sbatch --parsable --dependency=afterok:$id --kill-on-invalid-dep=yes \
    --time=1:00:00 --cpus-per-task=4 --mem=16G --job-name="${NAME}_improve_summary" \
    slurm/jed.sbatch bash slurm/improve_run.sh stage summary "$NAME")
echo "summary: job ${sid%%;*}"
echo "follow with: squeue -u \$USER"
