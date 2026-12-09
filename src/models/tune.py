"""Choose feature and model settings on the tuning patients.

    python -m src.models.tune --data data/processed/full --out data/results/full_tuning [--quick]

The tuning patients are training patients kept out of fitting (tuning_patients in
configs/models.yaml); validation and test are never read.
1. features: history window x lab hold, scored with LR and a default LightGBM
2. models, per task: LR over a C grid, LightGBM by successive halving, EBM over a small grid,
   and every model listed under `grids` (e.g. a plugin model) over all its combinations
3. the two best feature settings are compared again with the tuned LightGBM
Each choice keeps the simplest setting whose log loss is within one patient-bootstrap
standard error of the best. Writes summary tables (no patient rows) and best.yaml, a models
config for src.models.train.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.config import (DEFAULT_MODEL_CONFIG, DEFAULT_TUNING_CONFIG, deep_merge,
                        load_model_config, load_tuning_config)
from src.models.registry import class_name, make_model
from src.data.dataset import Dataset
from src.features.featurizer import Featurizer
from src.models.train import fit_and_tuning_rows, skip_reason, tuning_patients

BUILT_IN = ("lr", "lightgbm", "ebm")  # searched by their own method; variants share it




def row_loss(y, p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


class Scorer:
    """Skill = 1 - log loss / log loss of the training event rate (0 = no better than the
    rate, comparable across tasks). The same patient bootstrap is used for every task and
    candidate, so differences are paired."""

    def __init__(self, patients, n_boot: int, seed: int):
        self.ids = np.sort(np.asarray(list(patients)))
        rng = np.random.default_rng(seed)
        P = len(self.ids)
        self.counts = np.stack([np.bincount(rng.integers(0, P, P), minlength=P)
                                for _ in range(n_boot)]).astype(np.float64)
        self.tasks = {}

    def add_task(self, task: str, y, patients, rate: float) -> None:
        y = np.asarray(y, float)
        code = np.searchsorted(self.ids, np.asarray(patients))
        n = np.bincount(code, minlength=len(self.ids)).astype(np.float64)
        self.tasks[task] = (y, code, n, row_loss(y, np.full(len(y), rate)).mean())

    def __call__(self, task: str, p) -> dict:
        y, code, n, base = self.tasks[task]
        s = np.bincount(code, weights=row_loss(y, p), minlength=len(self.ids))
        boot = 1 - (self.counts @ s) / np.maximum(self.counts @ n, 1) / base
        return {"log_loss": s.sum() / n.sum(), "skill": 1 - s.sum() / n.sum() / base, "boot": boot}


def combine(scores: list) -> dict:
    """Mean skill over tasks (and models), with the paired bootstrap kept."""
    return {"log_loss": np.nan, "skill": float(np.mean([s["skill"] for s in scores])),
            "boot": np.mean([s["boot"] for s in scores], axis=0)}


def choose(table: list, key) -> int:
    """Index of the simplest candidate (lowest key) within one bootstrap SE of the best."""
    best = max(range(len(table)), key=lambda i: table[i]["skill"])
    for c in table:
        c["gap_to_best"] = table[best]["skill"] - c["skill"]
        c["se"] = float(np.std(table[best]["boot"] - c["boot"]))
        c["within_noise"] = bool(c["gap_to_best"] <= c["se"])
    pick = min((i for i, c in enumerate(table) if c["within_noise"]), key=lambda i: key(table[i]))
    for i, c in enumerate(table):
        c["chosen"] = i == pick
    return pick


def fit(name, settings, X, y, Xt, yt, names, seed, patients=None):
    return make_model(name, settings, seed).fit(X, y, Xt, yt, patients, names)


def save(table: list, path: Path) -> None:
    pd.DataFrame([{k: v for k, v in c.items() if k != "boot"} for c in table]).to_csv(path, index=False)


def log(msg: str, t0: float) -> None:
    print(f"[{(time.time() - t0) / 60:6.1f} min] {msg}", flush=True)


class Rows:
    """Fit rows (random order, so prefixes are random subsets) and tuning rows of each task."""

    def __init__(self, ds: Dataset, mcfg: dict, tasks: list, n_max: int, seed: int):
        m = deep_merge(mcfg, {"training": {"max_train_rows": n_max}})
        self.ds, self.parts = ds, {}
        for task in tasks:
            tr, tune = fit_and_tuning_rows(ds, task, m, seed)
            why = skip_reason(tr, tune, ds.rows(task, "val"),
                              mcfg["training"].get("min_event_patients", 5))
            if why:  # the same rule as training: a task it skips is not tuned
                print(f"{task}: SKIPPED, {why}", flush=True)
                continue
            order = np.random.default_rng(seed).permutation(len(tr))
            self.parts[task] = (tr.iloc[order].reset_index(drop=True), tune)

    def matrices(self, feat: Featurizer, task: str, n: int) -> tuple:
        tr, tune = self.parts[task]
        tr = tr.iloc[:n]
        return (feat(self.ds.hourly, self.ds.static, tr), tr["y"].to_numpy(), tr["subject_id"].to_numpy(),
                feat(self.ds.hourly, self.ds.static, tune), tune["y"].to_numpy())


def tune_features(ds, rows, scorer, mcfg, tcfg, seed, t0) -> tuple:
    fc, chunk = tcfg["features"], mcfg["training"]["chunk_stays"]
    gbm = {**mcfg["models"]["lightgbm"], "learning_rate": tcfg["lightgbm"]["search_learning_rate"]}
    table = []
    for w, h in itertools.product(fc["window_hours"], fc["lab_hold_hours"]):
        feat = Featurizer(ds, {**mcfg["features"], "window_hours": w, "lab_hold_hours": h}, chunk)
        per = []
        for task in rows.parts:
            X, y, _, Xt, yt = rows.matrices(feat, task, fc["fit_rows"])
            lr = fit("lr", {**mcfg["models"]["lr"], "C": fc["lr_C"]}, X, y, Xt, yt, feat.names, seed)
            gb = fit("lightgbm", gbm, X, y, Xt, yt, feat.names, seed)
            per += [scorer(task, lr.predict(Xt)), scorer(task, gb.predict(Xt))]
        table.append({"window_hours": w, "lab_hold_hours": h, "rows": len(y), **combine(per)})
        log(f"features window {w} h, lab hold {h} h: skill {table[-1]['skill']:.4f}", t0)
    default = (mcfg["features"]["window_hours"], mcfg["features"]["lab_hold_hours"])
    pick = choose(table, key=lambda c: ((c["window_hours"], c["lab_hold_hours"]) != default,
                                        c["window_hours"], abs(c["lab_hold_hours"] - default[1])))
    return table, pick


def halving(task, X, y, Xt, yt, names, scorer, base, gc, seed, t0) -> tuple:
    """Successive halving over random LightGBM settings; returns (table, chosen settings)."""
    rng = np.random.default_rng(seed)
    space = gc["space"]
    cands = [{k: base[k] for k in space}]  # the current config is always tried
    seen = {tuple(sorted(cands[0].items()))}
    for _ in range(100 * gc["candidates"]):
        if len(cands) >= gc["candidates"]:
            break
        c = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        if tuple(sorted(c.items())) not in seen:
            seen.add(tuple(sorted(c.items())))
            cands.append(c)
    lr, table, alive = gc["search_learning_rate"], [], list(range(len(cands)))
    for r, n in enumerate(gc["rounds"]):
        n, res = min(n, len(X)), {}
        for i in alive:
            m = fit("lightgbm", {**base, **cands[i], "learning_rate": lr}, X[:n], y[:n], Xt, yt,
                    names, seed)
            res[i] = {"task": task, "round": r + 1, "rows": n, **cands[i], "learning_rate": lr,
                      "trees": m.info["trees"], **scorer(task, m.predict(Xt))}
            table.append(res[i])
        log(f"{task} lightgbm round {r + 1}: {len(alive)} settings on {n} rows, best skill "
            f"{max(c['skill'] for c in res.values()):.4f}", t0)
        if r < len(gc["rounds"]) - 1:
            alive = sorted(alive, key=lambda i: -res[i]["skill"])[:max(1, math.ceil(len(alive) / 3))]
    last = [res[i] for i in alive]
    pick = choose(last, key=lambda c: (c["num_leaves"], -c["min_child_samples"], -c["reg_lambda"],
                                       c["colsample_bytree"]))
    best = {k: last[pick][k] for k in space}
    # a lower learning rate with more trees, kept if it is not worse
    slow_lr = gc["final_learning_rate"]
    slow = {**best, "learning_rate": slow_lr,
            "n_estimators": int(math.ceil(base["n_estimators"] * lr / slow_lr)),
            "early_stopping_rounds": int(math.ceil(base.get("early_stopping_rounds", 50) * lr / slow_lr))}
    n = last[pick]["rows"]
    m = fit("lightgbm", {**base, **slow}, X[:n], y[:n], Xt, yt, names, seed)
    s = {"task": task, "round": "final_rate", "rows": n, **best, "learning_rate": slow_lr,
         "trees": m.info["trees"], **scorer(task, m.predict(Xt))}
    s["chosen"] = s["skill"] >= last[pick]["skill"]
    last[pick]["chosen"] = not s["chosen"]
    table.append(s)
    return table, slow if s["chosen"] else {**best, "learning_rate": lr}


def grid_search(name, task, X, y, pat, Xt, yt, names, scorer, mcfg, grid, seed, t0) -> tuple:
    """Every combination of `grid` (values listed from simplest to most complex)."""
    keys, t = list(grid), []
    for idx in itertools.product(*(range(len(v)) for v in grid.values())):
        g = {k: grid[k][i] for k, i in zip(keys, idx)}
        m = fit(name, {**mcfg["models"][name], **g}, X, y, Xt, yt, names, seed, patients=pat)
        t.append({"task": task, "rows": len(X), **g, "_simplicity": idx, **scorer(task, m.predict(Xt))})
        log(f"{task} {name} {g}: skill {t[-1]['skill']:.4f}", t0)
    i = choose(t, key=lambda c: c["_simplicity"])
    for c in t:
        c.pop("_simplicity")
    return t, {k: t[i][k] for k in keys}


def grids_of(mcfg: dict, tcfg: dict) -> dict:
    grids = (tcfg.get("grids") or {}).get("models") or {}
    for name in grids:
        if name not in mcfg["models"]:
            raise SystemExit(f"tuning grid for {name!r}, which is not in the models config")
        if class_name(name, mcfg["models"][name]) in BUILT_IN:
            raise SystemExit(f"{name!r} is searched by the {class_name(name, mcfg['models'][name])} "
                             "search of tuning.yaml, not by a grid")
    return grids


def tune_models(ds, rows, scorer, feat, mcfg, tcfg, seed, t0) -> tuple:
    lc, gc, ec = tcfg["lr"], tcfg["lightgbm"], tcfg["ebm"]
    grids = grids_of(mcfg, tcfg)
    n_max = max(lc["fit_rows"], gc["rounds"][-1], ec["fit_rows"], tcfg["recheck_rows"],
                (tcfg.get("grids") or {}).get("fit_rows", 0))
    tables = {n: [] for n in (*BUILT_IN, *grids)}
    per_task = {n: {} for n in (*BUILT_IN, *grids)}
    kept = {}
    for task in rows.parts:
        X, y, pat, Xt, yt = rows.matrices(feat, task, n_max)
        log(f"{task}: {len(X)} fit rows, {len(Xt)} tuning rows, {X.shape[1]} features", t0)
        n = min(lc["fit_rows"], len(X))
        lr = fit("lr", {**mcfg["models"]["lr"], "C": lc["C"]}, X[:n], y[:n], Xt, yt, feat.names, seed)
        t = [{"task": task, "C": C, "rows": n, **scorer(task, p)}
             for C, p in lr.predict_each_C(Xt).items()]
        i = choose(t, key=lambda c: c["C"])  # smaller C = stronger regularisation
        grid = list(lc["C"])
        j = grid.index(t[i]["C"])
        per_task["lr"][task] = {"C": grid[max(0, j - 1):j + 2]}  # final runs re-pick among neighbours
        tables["lr"] += t
        log(f"{task} lr: C = {t[i]['C']}", t0)

        t, best = halving(task, X, y, Xt, yt, feat.names, scorer, mcfg["models"]["lightgbm"], gc,
                          seed, t0)
        tables["lightgbm"] += t
        per_task["lightgbm"][task] = best
        log(f"{task} lightgbm: {best}", t0)

        n = min(ec["fit_rows"], len(X))
        keys = list(ec["grid"])
        t = []
        for values in itertools.product(*ec["grid"].values()):
            g = dict(zip(keys, values))
            m = fit("ebm", {**mcfg["models"]["ebm"], **g}, X[:n], y[:n], Xt, yt, feat.names, seed,
                    patients=pat[:n])
            t.append({"task": task, "rows": n, **g, **scorer(task, m.predict(Xt))})
            log(f"{task} ebm {g}: skill {t[-1]['skill']:.4f}", t0)
        i = choose(t, key=lambda c: tuple(c[k] for k in keys))
        per_task["ebm"][task] = {k: t[i][k] for k in keys}
        tables["ebm"] += t
        for name, grid in grids.items():
            n = min(tcfg["grids"]["fit_rows"], len(X))
            t, per_task[name][task] = grid_search(name, task, X[:n], y[:n], pat[:n], Xt, yt,
                                                  feat.names, scorer, mcfg, grid, seed, t0)
            tables[name] += t
        kept[task] = X[:tcfg["recheck_rows"]].copy()
        del X
    return tables, per_task, kept


def recheck(ds, rows, scorer, mcfg, tcfg, ftable, pick, per_task, kept, seed, t0) -> tuple:
    """Chosen vs runner-up feature settings with the tuned LightGBM; switch only if clearly
    better."""
    others = [c for i, c in enumerate(ftable) if i != pick]
    if not others:
        return [], pick
    runner = max(range(len(ftable)), key=lambda i: -np.inf if i == pick else ftable[i]["skill"])
    table = []
    for label, i in (("chosen", pick), ("runner_up", runner)):
        c = ftable[i]
        feat = Featurizer(ds, {**mcfg["features"], "window_hours": c["window_hours"],
                               "lab_hold_hours": c["lab_hold_hours"]}, mcfg["training"]["chunk_stays"])
        per = []
        for task in rows.parts:
            tr, tune_rows = rows.parts[task]
            n = len(kept[task])  # same rows for both
            X = kept[task] if label == "chosen" else feat(ds.hourly, ds.static, tr.iloc[:n])
            y = tr["y"].to_numpy()[:n]
            Xt, yt = feat(ds.hourly, ds.static, tune_rows), tune_rows["y"].to_numpy()
            m = fit("lightgbm", {**mcfg["models"]["lightgbm"], **per_task["lightgbm"][task]},
                    X, y, Xt, yt, feat.names, seed)
            per.append(scorer(task, m.predict(Xt)))
        table.append({"features": label, "window_hours": c["window_hours"],
                      "lab_hold_hours": c["lab_hold_hours"], **combine(per)})
        log(f"recheck {label}: skill {table[-1]['skill']:.4f}", t0)
    keep = choose(table, key=lambda c: c["features"] != "chosen")
    return table, pick if keep == 0 else runner


def best_config(mcfg: dict, features: dict, per_task: dict) -> dict:
    best = copy.deepcopy(mcfg)
    best["features"].update(features)
    for name in best["models"]:
        s = best["models"][name] = best["models"][name] or {}  # empty block = defaults
        # a grid of its own first, else the built-in search of its class (variants share it)
        source = name if name not in BUILT_IN and per_task.get(name) else class_name(name, s)
        if source in per_task and per_task[source]:
            s["per_task"] = copy.deepcopy(per_task[source])
    best["tuned"] = {"by": "src.models.tune", "features": dict(features),
                     "note": "settings chosen on the tuning patients; variants use their family's"}
    return best


def tune(ds: Dataset, mcfg: dict, tcfg: dict, out: Path, tasks: list, seed: int = 0) -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    held = tuning_patients(ds, mcfg["training"].get("tuning_patients"), seed)
    if not held:
        raise SystemExit("set training.tuning_patients: tuning on validation would bias the results")
    n_max = max(tcfg["features"]["fit_rows"], tcfg["lr"]["fit_rows"],
                tcfg["lightgbm"]["rounds"][-1], tcfg["ebm"]["fit_rows"], tcfg["recheck_rows"],
                (tcfg.get("grids") or {}).get("fit_rows", 0))
    rows = Rows(ds, mcfg, tasks, n_max, seed)
    scorer = Scorer(held, tcfg["n_bootstrap"], seed)
    for task, (tr, tune_rows) in rows.parts.items():
        scorer.add_task(task, tune_rows["y"].to_numpy(), tune_rows["subject_id"].to_numpy(),
                        float(tr["y"].mean()))
    log(f"{len(held)} tuning patients, tasks {list(rows.parts)}", t0)

    ftable, pick = tune_features(ds, rows, scorer, mcfg, tcfg, seed, t0)
    save(ftable, out / "features.csv")
    chosen = {k: ftable[pick][k] for k in ("window_hours", "lab_hold_hours")}
    log(f"features chosen: {chosen}", t0)

    feat = Featurizer(ds, {**mcfg["features"], **chosen}, mcfg["training"]["chunk_stays"])
    tables, per_task, kept = tune_models(ds, rows, scorer, feat, mcfg, tcfg, seed, t0)
    for fam, t in tables.items():
        save(t, out / f"{fam}.csv")

    rtable, final = recheck(ds, rows, scorer, mcfg, tcfg, ftable, pick, per_task, kept, seed, t0)
    if rtable:
        save(rtable, out / "recheck.csv")
    if final != pick:
        chosen = {k: ftable[final][k] for k in ("window_hours", "lab_hold_hours")}
        log(f"features switched to {chosen} (model settings were tuned on the first choice)", t0)

    best = best_config(mcfg, chosen, per_task)
    (out / "best.yaml").write_text("# written by src.models.tune; use with src.models.train "
                                   "--config\n" + yaml.safe_dump(best, sort_keys=False))
    (out / "tuning_config.yaml").write_text(yaml.safe_dump(tcfg, sort_keys=False))
    log(f"done -> {out / 'best.yaml'}", t0)
    return best


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_MODEL_CONFIG)
    p.add_argument("--tuning-config", type=Path, default=DEFAULT_TUNING_CONFIG)
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--quick", action="store_true", help="tiny budgets, for the smoke test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", default=None, help="configs/profiles/<name>.yaml, e.g. demo")
    a = p.parse_args(argv)
    ds = Dataset(a.data)
    mcfg = load_model_config(a.config, a.profile)
    tcfg = load_tuning_config(a.tuning_config, a.profile, quick=a.quick)
    tune(ds, mcfg, tcfg, a.out, a.tasks or ds.cfg.label_columns, a.seed)


if __name__ == "__main__":
    main()
