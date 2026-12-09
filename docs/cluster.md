# Running on the EPFL Jed cluster

The full dataset needs about 64 GB of memory for the build. The full chain (tuning, three seeds, robustness) takes about a day of jobs, so it runs on Jed (SCITAS, CPU only, `academic` partition).

## Once

```bash
ssh <gaspar>@jed.hpc.epfl.ch
git clone git@github.com:tomvrakking/icu-robustness-ml.git && cd icu-robustness-ml
module load gcc python
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
# copy MIMIC-IV to data/raw/mimiciv/3.1/ (rsync from your machine, or wget with your PhysioNet login)
```

## A run

```bash
bash slurm/full_run.sh full            # all stages, chained: checks, build, tune, final seeds, summary
bash slurm/full_run.sh full tune       # start again from a stage
MODELS="lr lightgbm ebm my_model" bash slurm/full_run.sh full   # other models
sbatch --job-name=x slurm/jed.sbatch python -m src.models.train ...  # any single command
squeue -u $USER                        # running jobs
tail -f data/logs/full_build_<job id>.out
```

Each stage only starts if the previous one succeeded. Logs go to `data/logs/`. The test set is never scored by these scripts.

## Limits to know

- **Memory.** The `academic` partition allows at most 7000 MB per requested core, so the memory request must stay at or under 7000 MB times `--cpus-per-task`.
- **Threads.** `jed.sbatch` sets `OMP_NUM_THREADS` to the job's cores, and the models read it (`n_cpus()` in `src/models/summary_models.py`). Without this, LightGBM would use every core of the node.
- **Do not train on the login node.** Use `sbatch`, or `Sinteract` for an interactive session.
