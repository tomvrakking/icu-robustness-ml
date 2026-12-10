#!/bin/bash
# Chronos-3 features, same setup as full_hold8 (data/processed/full, lab hold 8 h, lr lightgbm
# ebm, seed 0, robustness --seeds 3 on the basic experiments), on Izar in stages; each stage
# starts only if the previous one succeeded.
#   tests       pytest in .venv-chronos (slurm/chronos.sbatch)
#   smoke       small training (vaso_4h, 50k rows) + robustness on 300 patients: timings
#   train       lr lightgbm ebm on Chronos features -> data/results/<name>
#   robustness  --seeds 3 -> data/results/<name>/robustness
# From the repo:  bash slurm/chronos_run.sh [name] [first stage] [last stage]
#   e.g. bash slurm/chronos_run.sh full_hold8_chronos tests smoke
# Logs: data/logs/<name>_<stage>_<job id>.out. The test set is never scored.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=data/processed/full
FEATURES=${FEATURES:-chronos}   # or both (summary + Chronos)
MODELS="lr lightgbm ebm"

stage() {
    local name=$2 r=data/results/$2
    case $1 in
        tests)
            python -m pytest -q -p no:warnings ;;
        smoke)
            mkdir -p "${r}_smoke"
            python - "${r}_smoke/models_config_in.yaml" <<'EOF'
import sys, yaml
from src.models.train import DEFAULT_MODEL_CONFIG
m = yaml.safe_load(DEFAULT_MODEL_CONFIG.read_text())
m["training"].update(max_train_rows=50000, max_tuning_rows=20000)
m["models"]["ebm"]["max_train_rows"] = 50000
m["chronos"]["pca_rows"] = 5000
open(sys.argv[1], "w").write(yaml.safe_dump(m, sort_keys=False))
EOF
            python -m src.models.train --data "$DATA" --out "${r}_smoke" \
                --config "${r}_smoke/models_config_in.yaml" --features "$FEATURES" \
                --models $MODELS --tasks vaso_4h --lab-hold-hours 8
            python -m src.evaluation.robustness --data "$DATA" \
                --results "${r}_smoke" --max-patients 300 --bootstrap 20 ;;
        train)
            python -m src.models.train --data "$DATA" --out "$r" \
                --features "$FEATURES" --models $MODELS --lab-hold-hours 8 ;;
        robustness)
            python -m src.evaluation.robustness --data "$DATA" --results "$r" \
                --seeds 3 ;;
        *) echo "unknown stage $1"; exit 1 ;;
    esac
}

if [ "${1:-}" = "stage" ]; then
    stage "$2" "$3"
    exit
fi

NAME=${1:-full_hold8_chronos}
FIRST=${2:-tests}
LAST=${3:-robustness}
STAGES=(tests smoke train robustness)
for s in "$FIRST" "$LAST"; do
    [[ " ${STAGES[*]} " == *" $s "* ]] || { echo "stages: ${STAGES[*]}"; exit 1; }
done
mkdir -p data/logs
dep=() started=0
for st in "${STAGES[@]}"; do
    [ "$st" = "$FIRST" ] && started=1
    [ $started = 1 ] || continue
    extra=()
    case $st in
        tests)      extra=(--qos=debug --time=1:00:00 --mem=32G) ;;
        smoke)      extra=(--time=12:00:00) ;;
        train)      extra=(--time=48:00:00) ;;
        robustness) extra=(--qos=long --time=7-00:00:00) ;;
    esac
    id=$(sbatch --parsable ${dep[@]+"${dep[@]}"} ${extra[@]+"${extra[@]}"} \
        --job-name="${NAME}_${st}" slurm/chronos.sbatch bash slurm/chronos_run.sh stage "$st" "$NAME")
    echo "$st: job $id"
    dep=(--dependency=afterok:$id --kill-on-invalid-dep=yes)
    [ "$st" = "$LAST" ] && break
done
echo "follow with: squeue -u \$USER   (a failed stage cancels the ones after it)"
