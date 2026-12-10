"""Logistic regression, LightGBM and EBM, the built-in models (contract: registry.Model).

New models go in src/models/plugins/ (docs/adding-a-model.md); these stay here because the
saved bundles refer to this module."""
from __future__ import annotations

import contextlib
import os
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.models.imputation import fill_values
from src.models.registry import Model, register


def n_cpus() -> int:
    """CPUs this job may use: OMP_NUM_THREADS (set by slurm/jed.sbatch), else the CPUs the
    process is allowed on. LightGBM and EBM would otherwise use every core of the machine,
    which on a shared node (or half a node in Slurm) makes them very slow."""
    env = os.environ.get("OMP_NUM_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK")
    if env and env.isdigit() and int(env) > 0:
        return int(env)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def _one_blas_thread():
    """Limits BLAS to one thread if threadpoolctl can (needs version 3.1 or newer)."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(1, "blas")
    except Exception:
        return contextlib.nullcontext()


@register("lr")
class LogisticModel(Model):
    """Imputation, missing flags, standardisation, then L2 logistic regression.

    imputation: median_flags (default) = training median + a 0/1 "missing" column per
    variable (on its __last, or __loc for Chronos features); median = training median only;
    normal = typical normal value (median for variables without one) + the missing columns. See src.models.imputation.
    iterative = each feature predicted from its most correlated features (IterativeImputer,
    fitted on a training subsample) + the missing columns.
    """

    IMPUTATIONS = ("median_flags", "median", "normal", "iterative")

    def __init__(self, C=(0.01,), clip_sd=10, max_iter=500, seed=0, imputation="median_flags",
                 iterative_rows=50_000, iterative_neighbours=20, iterative_rounds=5):
        if imputation not in self.IMPUTATIONS:
            raise ValueError(f"imputation must be one of {self.IMPUTATIONS}")
        self.C = [C] if np.isscalar(C) else list(C)
        self.clip_sd, self.max_iter, self.seed = clip_sd, max_iter, seed
        self.imputation = imputation
        self.iterative = (iterative_rows, iterative_neighbours, iterative_rounds)
        self.imputer = None

    def __setstate__(self, state):
        # models saved before `median` was renamed `fill` (and before the iterative imputer)
        if "median" in state:
            state["fill"] = state.pop("median")
        state.setdefault("imputer", None)
        self.__dict__.update(state)

    def _prepare(self, X):
        n = X.shape[1]
        Z = np.empty((len(X), n + len(self.flag_cols)), dtype=np.float32)
        for a in range(0, len(X), 100_000):  # in slices to save memory
            x, z = X[a:a + 100_000], Z[a:a + 100_000]
            nan = np.isnan(x)
            z[:, :n] = self._impute(x) if self.imputer is not None else np.where(nan, self.fill, x)
            z[:, n:] = nan[:, self.flag_cols]
            z -= self.mean
            z /= self.sd
            if self.clip_sd is not None:
                np.clip(z, -self.clip_sd, self.clip_sd, out=z)
        return Z

    def fit(self, X, y, X_val, y_val, patients, names, w=None, w_val=None):
        self.flag_cols = np.array([i for i, n in enumerate(names)
                                   if n.endswith(("__last", "__loc")) or np.isnan(X[:, i]).any()
                                   and "__" not in n], dtype=int)
        if self.imputation == "median":
            self.flag_cols = np.array([], dtype=int)
        n = X.shape[1]
        k = n + len(self.flag_cols)
        self.fill = np.zeros(n, np.float32)  # value put in place of NaN, per feature
        self.mean, self.sd = np.zeros(k, np.float32), np.ones(k, np.float32)
        if self.imputation == "iterative":
            sub = self._fit_imputer(X)
        for i in range(n):
            col = X[:, i].astype(np.float64)
            ok = ~np.isnan(col)
            if ok.any():
                self.fill[i] = np.median(col[ok])
            if self.imputation == "normal":
                normal = fill_values(names[i:i + 1], "normal")[0]
                if not np.isnan(normal):
                    self.fill[i] = normal
            if self.imputation == "iterative":
                col = sub[:, i]  # scaled on the imputed subsample
            else:
                col[~ok] = self.fill[i]
            self._scale(i, col)
        for j, i in enumerate(self.flag_cols):
            self._scale(n + j, np.isnan(X[:, i]).astype(np.float64))
        Z, Zv = self._prepare(X), self._prepare(X_val)
        best, self.candidates, self.tuning_loss = None, {}, {}  # every C is kept
        for C in self.C:
            m = LogisticRegression(C=C, max_iter=self.max_iter, random_state=self.seed).fit(
                Z, y, sample_weight=w)
            self.candidates[C] = m
            loss = log_loss(y_val, m.predict_proba(Zv)[:, 1], labels=[0, 1], sample_weight=w_val)
            self.tuning_loss[C] = float(loss)
            if best is None or loss < best:
                best, self.model = loss, m
                self.info = {"C": C, "iterations": int(m.n_iter_[0]),
                             "converged": bool(m.n_iter_[0] < self.max_iter)}
        return self

    def _fit_imputer(self, X):
        """Fits the imputer on a training subsample and returns that subsample imputed."""
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        from sklearn.linear_model import BayesianRidge
        rows, neighbours, rounds = self.iterative
        rng = np.random.default_rng(self.seed)
        sub = X[np.sort(rng.choice(len(X), rows, replace=False))] if len(X) > rows else X
        # never-observed columns are set to 0 (keep_empty_features breaks the imputer in 1.3)
        self.empty = np.isnan(sub).all(axis=0)
        self.imputer = IterativeImputer(
            estimator=BayesianRidge(), initial_strategy="median", max_iter=rounds,
            n_nearest_features=min(neighbours, X.shape[1] - 1) or None, skip_complete=True,
            random_state=self.seed)
        # many tiny regressions: multithreaded BLAS makes them ~50x slower
        with warnings.catch_warnings(), _one_blas_thread():
            warnings.simplefilter("ignore")  # convergence warnings after `rounds` rounds
            self.imputer.fit(self._zero_empty(sub))
        return self._impute(sub)

    def _zero_empty(self, x):
        """Input of the imputer: never-observed columns set to 0, in float64. In float32 its
        regressions diverge on real features (mixed scales, near-copies of a variable): on the
        MIMIC-IV demo the imputed values reached 1e20 in two rounds, then NaN."""
        x = x.astype(np.float64)
        x[:, self.empty] = np.nan_to_num(x[:, self.empty])
        return x

    def _impute(self, x):
        with warnings.catch_warnings(), _one_blas_thread():
            warnings.simplefilter("ignore")
            return self.imputer.transform(self._zero_empty(x)).astype(np.float32)

    def _scale(self, i, col):
        self.mean[i] = col.mean()
        sd = col.std()
        self.sd[i] = sd if sd > 1e-6 else 1.0

    def predict(self, X):
        return self.model.predict_proba(self._prepare(X))[:, 1]

    def predict_each_C(self, X) -> dict:
        Z = self._prepare(X)
        return {C: m.predict_proba(Z)[:, 1] for C, m in self.candidates.items()}

    def learning_curve(self) -> list:
        return [("C", C, l) for C, l in self.tuning_loss.items()]


@register("lightgbm")
class LightGBMModel(Model):
    """imputation: none (default) = NaN is handled by LightGBM itself; median = NaN replaced
    by the training median first (to compare with the native handling)."""

    def __init__(self, early_stopping_rounds=50, seed=0, imputation="none", **params):
        if imputation not in ("none", "median"):
            raise ValueError("imputation must be 'none' or 'median'")
        self.early, self.seed, self.params = early_stopping_rounds, seed, params
        self.imputation = imputation

    def _fill(self, X):
        if self.imputation == "none":
            return X
        return np.where(np.isnan(X), self.fill, X).astype(np.float32)

    def fit(self, X, y, X_val, y_val, patients, names, w=None, w_val=None):
        import lightgbm as lgb
        if self.imputation == "median":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # never-observed columns
                med = np.nanmedian(X, axis=0)
            self.fill = np.where(np.isnan(med), 0.0, med).astype(np.float32)
            X, X_val = self._fill(X), self._fill(X_val)
        self.model = lgb.LGBMClassifier(objective="binary", random_state=self.seed, verbose=-1,
                                        **{"n_jobs": n_cpus(), **self.params})
        self.model.fit(X, y, sample_weight=w, eval_X=(X_val,), eval_y=(y_val,),
                       eval_sample_weight=None if w_val is None else [w_val],
                       eval_metric="binary_logloss",
                       callbacks=[lgb.early_stopping(self.early, verbose=False)])
        self.info = {"trees": int(self.model.best_iteration_ or self.params.get("n_estimators", 100))}
        return self

    def predict(self, X):
        return self.model.predict_proba(self._fill(X))[:, 1]

    def learning_curve(self) -> list:
        ev = getattr(self.model, "evals_result_", None) or {}
        losses = next(iter(ev.values()), {}).get("binary_logloss", [])
        return [("trees", i + 1, l) for i, l in enumerate(losses)]


@register("ebm")
class EBMModel(Model):
    def __init__(self, max_train_rows=None, outer_bags=4, validation_size=0.15, seed=0, **params):
        self.max_train_rows, self.outer_bags = max_train_rows, outer_bags
        self.validation_size, self.seed, self.params = validation_size, seed, params

    def fit(self, X, y, X_val, y_val, patients, names, w=None, w_val=None):
        from interpret.glassbox import ExplainableBoostingClassifier
        rng = np.random.default_rng(self.seed)
        patients = np.asarray(patients)
        if self.max_train_rows and len(X) > self.max_train_rows:
            keep = np.sort(rng.choice(len(X), self.max_train_rows, replace=False))
            X, y, patients = X[keep], y[keep], patients[keep]
            w = None if w is None else np.asarray(w)[keep]
        # each bag holds out whole patients for early stopping
        ids, code = np.unique(patients, return_inverse=True)
        bags = np.ones((len(X), self.outer_bags), dtype=np.int8)
        for b in range(self.outer_bags):
            for _ in range(100):
                held = rng.random(len(ids)) < self.validation_size
                h = held[code]
                if h.any() and all(len(np.unique(y[m])) == 2 for m in (h, ~h)):
                    break
            else:
                raise ValueError("too few patients with events for patient-level EBM bags")
            bags[h, b] = -1
        # constant columns break the binning
        self.used = np.array([i for i in range(X.shape[1])
                              if len(np.unique(X[:1000, i][~np.isnan(X[:1000, i])])) > 1
                              or len(np.unique(X[:, i][~np.isnan(X[:, i])])) > 1], dtype=int)
        self.model = ExplainableBoostingClassifier(
            feature_names=[names[i] for i in self.used],
            feature_types=["continuous"] * len(self.used),
            outer_bags=self.outer_bags, random_state=self.seed,
            **{"n_jobs": n_cpus(), **self.params})
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Missing values detected")
            self.model.fit(X[:, self.used], y, sample_weight=w, bags=bags)
        self.info = {"rows": len(X), "features": len(self.used)}
        return self

    def predict(self, X):
        return self.model.predict_proba(X[:, self.used])[:, 1]

