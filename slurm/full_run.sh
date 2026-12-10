#!/bin/bash
# Full run on Jed in stages; each stage starts only if the previous one succeeded.
#   1 checks   tests + the whole chain on 2000 patients (quick tuning, 2 seeds)
#   2 build    full dataset, leakage checks, lr/lightgbm/ebm with the current settings
#   3 tune     src.models.tune -> data/results/<name>_tuning/best.yaml
#   4 final    one job per seed: every model with best.yaml, then robustness
#   5 summary  mean and spread over seeds, gain over the stage 2 models, tuning figures
# On Jed, from the repo:
#   bash slurm/full_run.sh [name] [first stage]    e.g. bash slurm/full_run.sh full tune
# Logs: data/logs/<name>_<stage>_<job id>.out. The test set is never scored.
set -euo pipefail
cd "$(dirname "$0")/.."
bash slurm/check_python.sh   # fail now, not inside a queued job

MIMIC=data/raw/mimiciv/3.1
# models to train (blocks of configs/models.yaml); add one: MODELS="... my_model" bash slurm/full_run.sh
MODELS="${MODELS:-lr lightgbm ebm lr_median lr_normal lr_iterative lr_masked lightgbm_median lightgbm_masked}"
SEEDS=(0 1 2)

stage() {
    local name=$2 r=data/results/$2 d=data/processed/$2
    case $1 in
        checks)
            python -m pytest -q
            python -m src.run_all --mimic-dir "$MIMIC" --name smoke --sample-patients 2000 --models $MODELS
            python -m src.models.tune --data data/processed/smoke --out data/results/smoke_tuning --quick
            for s in 0 1; do
                python -m src.models.train --data data/processed/smoke --models $MODELS --seed $s \
                    --config data/results/smoke_tuning/best.yaml --out data/results/smoke_final/seed$s
                python -m src.evaluation.robustness --data data/processed/smoke \
                    --results data/results/smoke_final/seed$s --max-patients 300 --bootstrap 20
            done
            python -m src.evaluation.seeds --runs data/results/smoke_final/seed0 data/results/smoke_final/seed1 \
                --before data/results/smoke --out data/results/smoke_final
            python -m src.visualization.tuning --tuning data/results/smoke_tuning \
                --results data/results/smoke_final/seed0 ;;
        build)
            python -m src.run_all --mimic-dir "$MIMIC" --name "$name" ;;
        tune)
            python -m src.models.tune --data "$d" --out "${r}_tuning" ;;
        final)
            local s=${SLURM_ARRAY_TASK_ID:?run as an array job}
            python -m src.models.train --data "$d" --models $MODELS --seed "$s" \
                --config "${r}_tuning/best.yaml" --out "${r}_final/seed$s"
            python -m src.evaluation.robustness --data "$d" --results "${r}_final/seed$s" ;;
        summary)
            python -m src.evaluation.seeds --runs $(printf "${r}_final/seed%s " "${SEEDS[@]}") \
                --before "$r" --out "${r}_final"
            python -m src.visualization.tuning --tuning "${r}_tuning" --results "${r}_final/seed0" ;;
        *) echo "unknown stage $1"; exit 1 ;;
    esac
}

if [ "${1:-}" = "stage" ]; then
    stage "$2" "$3"
    exit
fi

NAME=${1:-full}
FIRST=${2:-checks}
STAGES=(checks build tune final summary)
[[ " ${STAGES[*]} " == *" $FIRST "* ]] || { echo "first stage must be one of: ${STAGES[*]}"; exit 1; }
mkdir -p data/logs
dep=() started=0
for st in "${STAGES[@]}"; do
    [ "$st" = "$FIRST" ] && started=1
    [ $started = 1 ] || continue
    extra=()
    case $st in
        # academic partition: at most 7000 MB per core requested
        checks)  extra=(--time=8:00:00 --cpus-per-task=16 --mem=104G) ;;
        final)   extra=(--array=0-$((${#SEEDS[@]} - 1))) ;;
        summary) extra=(--time=1:00:00 --cpus-per-task=4 --mem=16G) ;;
    esac
    id=$(sbatch --parsable ${dep[@]+"${dep[@]}"} ${extra[@]+"${extra[@]}"} --job-name="${NAME}_${st}" \
        slurm/jed.sbatch bash slurm/full_run.sh stage "$st" "$NAME")
    id=${id%%;*}
    echo "$st: job $id"
    dep=(--dependency=afterok:$id --kill-on-invalid-dep=yes)
done
echo "follow with: squeue -u \$USER   (a failed stage cancels the ones after it)"
