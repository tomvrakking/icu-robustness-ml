"""Logistic regression, LightGBM and EBM behind one interface.

    model.fit(X, y, X_val, y_val, patients, names, w, w_val);  model.predict(X) -> probabilities
Everything learned (medians, means, hyperparameters) comes from train / validation only.
w / w_val = row weights (None = 1), used in the loss and for early stopping / model choice;
medians and standardisation are not weighted.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


class LogisticModel:
    """Median filling + 'never measured' flags + standardisation + L2 logistic regression."""

    def __init__(self, C=(0.01,), clip_sd=10, max_iter=500, seed=0):
        self.C = [C] if np.isscalar(C) else list(C)
        self.clip_sd, self.max_iter, self.seed = clip_sd, max_iter, seed

    def _prepare(self, X):
        n = X.shape[1]
        Z = np.empty((len(X), n + len(self.flag_cols)), dtype=np.float32)
        for a in range(0, len(X), 100_000):  # in slices: no full-size temporary arrays
            x, z = X[a:a + 100_000], Z[a:a + 100_000]
            nan = np.isnan(x)
            z[:, :n] = np.where(nan, self.median, x)
            z[:, n:] = nan[:, self.flag_cols]
            z -= self.mean
            z /= self.sd
            if self.clip_sd is not None:
                np.clip(z, -self.clip_sd, self.clip_sd, out=z)
        return Z

    def fit(self, X, y, X_val, y_val, patients, names, w=None, w_val=None):
        self.flag_cols = np.array([i for i, n in enumerate(names)
                                   if n.endswith("__last") or np.isnan(X[:, i]).any()
                                   and "__" not in n], dtype=int)
        n = X.shape[1]
        k = n + len(self.flag_cols)
        self.median = np.zeros(n, np.float32)
        self.mean, self.sd = np.zeros(k, np.float32), np.ones(k, np.float32)
        for i in range(n):
            col = X[:, i].astype(np.float64)
            ok = ~np.isnan(col)
            if ok.any():
                self.median[i] = np.median(col[ok])
            col[~ok] = self.median[i]
            self._scale(i, col)
        for j, i in enumerate(self.flag_cols):
            self._scale(n + j, np.isnan(X[:, i]).astype(np.float64))
        Z, Zv = self._prepare(X), self._prepare(X_val)
        best = None
        for C in self.C:
            m = LogisticRegression(C=C, max_iter=self.max_iter, random_state=self.seed).fit(
                Z, y, sample_weight=w)
            loss = log_loss(y_val, m.predict_proba(Zv)[:, 1], labels=[0, 1], sample_weight=w_val)
            if best is None or loss < best:
                best, self.model = loss, m
                self.info = {"C": C, "iterations": int(m.n_iter_[0]),
                             "converged": bool(m.n_iter_[0] < self.max_iter)}
        return self

    def _scale(self, i, col):
        self.mean[i] = col.mean()
        sd = col.std()
        self.sd[i] = sd if sd > 1e-6 else 1.0

    def predict(self, X):
        return self.model.predict_proba(self._prepare(X))[:, 1]


class LightGBMModel:
    """Gradient-boosted trees; missing values handled natively."""

    def __init__(self, early_stopping_rounds=50, seed=0, **params):
        self.early, self.seed, self.params = early_stopping_rounds, seed, params

    def fit(self, X, y, X_val, y_val, patients, names, w=None, w_val=None):
        import lightgbm as lgb
        self.model = lgb.LGBMClassifier(objective="binary", random_state=self.seed, verbose=-1,
                                        **self.params)
        self.model.fit(X, y, sample_weight=w, eval_set=[(X_val, y_val)],
                       eval_sample_weight=None if w_val is None else [w_val],
                       eval_metric="binary_logloss",
                       callbacks=[lgb.early_stopping(self.early, verbose=False)])
        self.info = {"trees": int(self.model.best_iteration_ or self.params.get("n_estimators", 100))}
        return self

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1]


class EBMModel:
    """Explainable Boosting Machine: one learned curve per feature."""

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
        # early stopping inside each bag uses other patients than the ones it learns from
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
        # constant columns (e.g. never measured) carry no information and break binning
        self.used = np.array([i for i in range(X.shape[1])
                              if len(np.unique(X[:1000, i][~np.isnan(X[:1000, i])])) > 1
                              or len(np.unique(X[:, i][~np.isnan(X[:, i])])) > 1], dtype=int)
        self.model = ExplainableBoostingClassifier(
            feature_names=[names[i] for i in self.used],
            feature_types=["continuous"] * len(self.used),
            outer_bags=self.outer_bags, random_state=self.seed, **self.params)
        with warnings.catch_warnings():  # EBM plots do not show the curve value for "missing"
            warnings.filterwarnings("ignore", message="Missing values detected")
            self.model.fit(X[:, self.used], y, sample_weight=w, bags=bags)
        self.info = {"rows": len(X), "features": len(self.used)}
        return self

    def predict(self, X):
        return self.model.predict_proba(X[:, self.used])[:, 1]


MODELS = {"lr": LogisticModel, "lightgbm": LightGBMModel, "ebm": EBMModel}


def make_model(name: str, settings: dict, seed: int = 0):
    return MODELS[name](seed=seed, **settings)
