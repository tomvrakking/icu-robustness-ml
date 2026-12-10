"""Chronos-3 features at each prediction time T, from the last context_hours bins before T.

The encoder reads the whole window in both directions, so every prediction time gets its own
window, which ends at bin T-1. The variables observed in a window go through the encoder
together (they attend to each other). Per variable:
  __c0.. its [REG] embedding projected on a PCA fitted on training windows
  __loc, __scale  mean and SD of its values in the window (the encoder only sees them rescaled)
NaN = not observed in the window. Time features and static inputs as in summary.py; with kind
"both", the summary features come first.

The model runs on the GPU if there is one (settings in configs/models.yaml, `chronos`). It is
not saved with the bundle: it is loaded again, offline, from the Hugging Face cache.

    python -m src.features.chronos --data data/processed/full   (environment and speed check)
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.features.featurizer import Featurizer
from src.features.summary import TIME_FEATURES, StaticEncoder, _chunks, prediction_rows

STATS = ("loc", "scale")
_CACHES: dict = {}  # features of windows already seen, shared by featurizers with the same model


def chronos_feature_names(variables: list, components: int) -> list:
    return [f"{v}__{x}" for v in variables for x in [f"c{j}" for j in range(components)] + list(STATS)]


def windows(values: np.ndarray, first: np.ndarray, rows: np.ndarray, hours: int) -> np.ndarray:
    """(keys, variables, hours) array of the bins T-hours..T-1 of each key (NaN before the stay)."""
    idx = rows[:, None] - np.arange(hours - 1, -1, -1)
    ok = idx >= first[:, None]
    w = values[np.where(ok, idx, 0)]
    w[~ok] = np.nan
    return np.ascontiguousarray(w.transpose(0, 2, 1))


def torch_encoder(c: dict):
    """encode(context (series, hours), group (series,)) -> ([REG] embedding, loc, scale)."""
    import torch
    from chronos import Chronos3Pipeline
    device = c["device"] if c["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, c["dtype"]) if device.startswith("cuda") else torch.float32
    model = Chronos3Pipeline.from_pretrained(c["model"], revision=c["revision"], device_map=device,
                                             dtype=dtype).model.eval()
    if c.get("compile") and device.startswith("cuda"):
        model.encoder.compile(dynamic=False)  # one batch shape, so one compiled graph
    size = c["batch_series"]

    def encode(context, group):
        # always the same batch shape (padded with series of their own group), so that a
        # window gives the same numbers whatever it is batched with
        n = len(context)
        ctx = np.zeros((size, context.shape[1]), np.float32)
        ctx[:n] = context
        g = np.r_[group, group.max() + 1 + np.arange(size - n)].astype(np.int64)
        with torch.inference_mode():
            hidden, emb = model.encode(context=torch.from_numpy(ctx).to(device),
                                       group_ids=torch.from_numpy(g).to(device))
        hidden = hidden[:, -emb.inputs_embeds.shape[1]:]  # patches, [REG], forecast patch
        loc, scale = (x.reshape(size)[:n].float().cpu().numpy() for x in emb.loc_scale[:2])
        return hidden[:n, -2].float().cpu().numpy(), loc, scale

    return encode


class ChronosFeaturizer:
    """Same interface as featurizer.Featurizer: names, settings, __call__(hourly, static, rows)."""

    def __init__(self, ds, mcfg: dict, kind: str = "chronos"):
        if kind not in ("chronos", "both"):
            raise ValueError("kind must be 'chronos' or 'both'")
        c = dict(mcfg["chronos"])
        self.kind, self.c, self.hours = kind, c, c["context_hours"]
        self.chunk_stays, self.variables = mcfg["training"]["chunk_stays"], ds.variables
        self.k = c["components"]
        if c["batch_series"] < len(self.variables):
            raise ValueError("batch_series must hold a whole window (one series per variable)")
        self.chronos_names = chronos_feature_names(self.variables, self.k)
        if kind == "both":
            self.summary = Featurizer(ds, mcfg["features"], self.chunk_stays)
            self.settings = {**mcfg["features"], "kind": kind, "chronos": c}
            self.names = self.summary.names + self.chronos_names
        else:
            train = ds.split.loc[ds.split["split"] == "train", "stay_id"]
            self.encoder = StaticEncoder().fit(ds.static[ds.static["stay_id"].isin(train)])
            # read by robustness.affected_rows: only the last context_hours bins are used
            self.settings = {"kind": kind, "full_history": False, "window_hours": self.hours,
                             "chronos": c}
            self.names = TIME_FEATURES + self.chronos_names + self.encoder.names
        self._fit_pca(ds, mcfg["seed"])

    # --- the model, not saved with the bundle ------------------------------------------
    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_encode"}

    def _encoder(self):
        if getattr(self, "_encode", None) is None:
            self._encode = torch_encoder(self.c)
        return self._encode

    def _cache(self) -> dict:
        return _CACHES.setdefault(self.fingerprint, {})

    # --- features ----------------------------------------------------------------------
    def _parts(self, hourly, rows):
        """(positions in rows, time features, windows) in slices of at most `slice_rows` keys."""
        for hp, where in _chunks(hourly, rows, self.chunk_stays):
            first, last, time, _, _ = prediction_rows(hp, rows.iloc[where])
            values = hp[self.variables].to_numpy(np.float32)
            for a in range(0, len(where), self.c["slice_rows"]):
                s = slice(a, a + self.c["slice_rows"])
                yield where[s], time[s], windows(values, first[s], last[s], self.hours)

    def _embed(self, w: np.ndarray):
        """[REG] embedding, loc and scale of every observed series, with its key and variable."""
        observed = ~np.isnan(w).all(axis=2)
        key, var = np.nonzero(observed)
        context = w[key, var]
        out = [], [], []
        if len(key):
            # batches of whole windows: series of one window must see each other
            ends = np.r_[np.flatnonzero(np.diff(key)) + 1, len(key)]
            a = 0
            while a < len(key):
                b = ends[np.searchsorted(ends, a + self.c["batch_series"], "right") - 1]
                for o, x in zip(out, self._encoder()(context[a:b], key[a:b] - key[a])):
                    o.append(x)
                a = b
        reg, loc, scale = (np.concatenate(o) if o else np.empty(0) for o in out)
        return key, var, reg.reshape(len(key), -1), loc, scale

    def _chronos_block(self, w: np.ndarray) -> np.ndarray:
        cache = self._cache()
        ids = [hashlib.blake2b(x.tobytes(), digest_size=16).digest() for x in w]
        out = np.full((len(w), len(self.chronos_names)), np.nan, np.float32)
        todo = [i for i, d in enumerate(ids) if d not in cache]
        for i, d in enumerate(ids):
            if d in cache:
                out[i] = cache[d]
        if todo:
            key, var, reg, loc, scale = self._embed(w[todo])
            block = np.full((len(todo), len(self.variables), self.k + 2), np.nan, np.float32)
            for v in np.unique(var):
                m = var == v
                block[key[m], v, :self.k] = (reg[m] - self.pca_mean[v]) @ self.pca_axes[v].T
            block[key, var, self.k], block[key, var, self.k + 1] = loc, scale
            out[todo] = block.reshape(len(todo), -1)
            room = self.c["cache_rows"] - len(cache)
            for j in range(min(room, len(todo))):
                cache[ids[todo[j]]] = out[todo[j]].copy()
        return out

    def __call__(self, hourly: pd.DataFrame, static: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
        n = len(self.chronos_names)
        X = np.empty((len(rows), len(self.names)), np.float32)
        if self.kind == "both":
            X[:, :-n] = self.summary(hourly, static, rows)
            at = len(self.summary.names)
        else:
            X[:, len(TIME_FEATURES) + n:] = self.encoder.transform(static, rows["stay_id"].to_numpy())
            at = len(TIME_FEATURES)
        for where, time, w in self._parts(hourly, rows):
            if self.kind == "chronos":
                X[where, :len(TIME_FEATURES)] = time
            X[where, at:at + n] = self._chronos_block(w)
        return X

    def _fit_pca(self, ds, seed: int) -> None:
        """PCA of each variable's [REG] embedding on windows of `pca_rows` training keys."""
        train = ds.split.loc[ds.split["split"] == "train", "stay_id"]
        keys = ds.labels.loc[ds.labels["stay_id"].isin(train), ["stay_id", "pred_hour"]]
        if len(keys) > self.c["pca_rows"]:
            keys = keys.sample(self.c["pca_rows"], random_state=seed)
        keys = keys.sort_values(["stay_id", "pred_hour"]).reset_index(drop=True)
        regs = {}
        for _, _, w in self._parts(ds.hourly, keys):
            _, var, reg, _, _ = self._embed(w)
            for v in np.unique(var):
                regs.setdefault(v, []).append(reg[var == v])
        d = next(iter(regs.values()))[0].shape[1] if regs else 1
        self.pca_mean = np.zeros((len(self.variables), d), np.float32)
        self.pca_axes = np.zeros((len(self.variables), self.k, d), np.float32)
        for v, parts in regs.items():
            r = np.concatenate(parts).astype(np.float64)
            self.pca_mean[v] = r.mean(axis=0)
            if len(r) > 1:
                axes = np.linalg.svd(r - r.mean(axis=0), full_matrices=False)[2][:self.k]
                self.pca_axes[v, :len(axes)] = axes
        self.fingerprint = hashlib.blake2b(
            repr(sorted(self.c.items())).encode() + self.pca_mean.tobytes() + self.pca_axes.tobytes(),
            digest_size=16).hexdigest()


def check(argv=None) -> None:
    """On a GPU node: versions, GPU, our encoder vs Chronos3Pipeline.embed, same numbers in
    any batch, no leakage, and speed. Only aggregate numbers are printed."""
    import argparse
    import time
    from pathlib import Path

    import torch
    import yaml

    from src.evaluation.leakage_checks import future_blanked
    from src.models.train import DEFAULT_MODEL_CONFIG, Dataset

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_MODEL_CONFIG)
    p.add_argument("--rows", type=int, default=20000, help="validation keys for the speed test")
    a = p.parse_args(argv)
    import chronos
    import transformers
    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), transformers "
          f"{transformers.__version__}, chronos {getattr(chronos, '__version__', '?')}")
    print(f"GPU: {torch.cuda.is_available() and torch.cuda.get_device_name(0)}, "
          f"architectures in this torch: {torch.cuda.get_arch_list()}", flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("PROBLEM: no GPU visible")
    mcfg = yaml.safe_load(a.config.read_text())
    mcfg["chronos"]["pca_rows"] = 2000
    ds = Dataset(a.data)
    t0 = time.time()
    feat = ChronosFeaturizer(ds, mcfg)
    print(f"model loaded and PCA fitted on 2000 windows in {time.time() - t0:.0f}s", flush=True)

    val = ds.split.loc[ds.split["split"] == "val", "stay_id"]
    keys = ds.labels.loc[ds.labels["stay_id"].isin(val), ["stay_id", "pred_hour"]]
    keys = keys.sample(min(a.rows, len(keys)), random_state=0).sort_values(
        ["stay_id", "pred_hour"]).reset_index(drop=True)
    w = np.concatenate([x for _, _, x in feat._parts(ds.hourly, keys.iloc[:200])])
    key, var, reg, loc, _ = feat._embed(w)
    from chronos import Chronos3Pipeline
    pipe = Chronos3Pipeline.from_pretrained(feat.c["model"], revision=feat.c["revision"],
                                            device_map="cuda", dtype=getattr(torch, feat.c["dtype"]))
    ref = pipe.embed([x[~np.isnan(x).all(axis=1)] for x in w], batch_size=feat.c["batch_series"])[0]
    ref = np.concatenate([e[:, -2].float().numpy() for e in ref])
    gap = np.abs(reg - ref).max() / np.abs(ref).max()
    print(f"CHECK encoder vs Chronos3Pipeline.embed: largest relative gap {gap:.1e} -> "
          f"{'OK' if gap < 1e-2 else 'PROBLEM'}")
    # float16 rounding depends a little on the other windows of the batch (float32: ~1e-6)
    alone = np.concatenate([feat._embed(w[i:i + 1])[2] for i in range(20)])
    gap = np.abs(alone - reg[:len(alone)]).max() / np.abs(reg).max()
    print(f"CHECK one window alone vs in a batch: largest relative gap {gap:.1e} -> "
          f"{'OK' if gap < 1e-2 else 'PROBLEM'}")
    print(f"observed variables per window: mean {np.bincount(key).mean():.1f} of "
          f"{len(feat.variables)}", flush=True)
    changed = future_blanked(ds, feat, n_stays=100)
    print(f"CHECK features changed by removing bins >= T: {changed} -> "
          f"{'OK' if changed == 0 else 'PROBLEM'}", flush=True)

    _CACHES.clear()
    torch.cuda.synchronize()
    t0 = time.time()
    feat(ds.hourly, ds.static, keys)
    torch.cuda.synchronize()
    rate = len(keys) / (time.time() - t0)
    t0 = time.time()
    feat(ds.hourly, ds.static, keys)
    print(f"speed: {rate:.0f} windows/s ({len(keys)} validation windows); "
          f"again from the cache in {time.time() - t0:.1f}s")
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    n_val = int(ds.labels["stay_id"].isin(val).sum())
    print(f"=> one pass over the {n_val} validation keys ~ {n_val / rate / 3600:.1f} h")


if __name__ == "__main__":
    check()
