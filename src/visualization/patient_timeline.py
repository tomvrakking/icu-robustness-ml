"""Timeline of one ICU stay: vitals, labs and treatments on a shared time axis.

Meant to build intuition (what changes before a vasopressor start or death?).
It shows the WHOLE stay, including what happens after each prediction time,
so it is for exploration only, never a model input.

    python -m src.visualization.patient_timeline \
        --mimic-dir data/raw/mimiciv/3.1 \
        --data data/processed/full --sample 3 --with-event vaso

    ... --stay-id 30000000 --stay-id 30000001      # specific stays

Figures are written to data/figures/ (git-ignored): they contain patient-level
data and must not be shared outside the team or pasted into AI tools.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.config import DataConfig  # noqa: E402
from src.data.io import read_filtered  # noqa: E402

# Reference palette (dataviz skill), light mode
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
S1, S2, S3, S7 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"  # blue, orange, aqua, violet
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#2a78d6", "#f0efec", "#e34948"])

VITAL_PANELS = [  # (title, [(column, label, colour)])
    ("Heart rate (bpm)", [("heart_rate", "HR", S1)]),
    ("Blood pressure (mmHg)", [("sbp", "systolic", S1), ("map", "mean", S2), ("dbp", "diastolic", S3)]),
    ("SpO2 (%)", [("spo2", "SpO2", S1)]),
    ("Respiratory rate (/min)", [("resp_rate", "RR", S1)]),
    ("Temperature (°C)", [("temperature", "temp", S1)]),
    ("GCS (3-15)", [("gcs", "GCS", S1)]),
    ("Urine output (mL per hour)", [("urine_output", "urine", S1)]),
]
S4 = "#eda100"  # yellow
TREATMENT_COLOURS = {"vasopressor": S2, "sedation": S7, "dialysis": S3, "inotropes": S4,
                     "arterial_line": MUTED, "ventilated": S1}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_processed(data_dir: Path):
    data_dir = Path(data_dir)
    cfg = DataConfig(yaml.safe_load((data_dir / "data_config.yaml").read_text()))
    stays = pd.read_parquet(data_dir / "stays.parquet")
    hourly = pd.read_parquet(data_dir / "hourly.parquet")
    return cfg, stays, hourly


def load_treatment_intervals(mimic_dir: Path, stay_ids, cfg: DataConfig) -> pd.DataFrame:
    """All vasopressor + treatment records (whether or not used as model inputs)."""
    mimic_dir = Path(mimic_dir)
    groups = {}  # itemid -> group name
    for name, o in cfg.outcomes.items():
        for i in o.get("itemids", []):
            groups[i] = "vasopressor" if name == "vaso" else name
    for g in cfg.optional_groups.values():  # all groups, enabled or not (context only)
        for name, spec in g["variables"].items():
            if spec["source"] in ("input", "procedure") and spec.get("itemids"):
                for i in spec["itemids"]:
                    groups[i] = name
    labels = pd.read_csv(mimic_dir / "icu/d_items.csv.gz", usecols=["itemid", "label"])
    labels = labels.set_index("itemid")["label"]
    parts = []
    for table in ["inputevents", "procedureevents"]:
        cols = ["stay_id", "starttime", "endtime", "itemid", "statusdescription"]
        if table == "inputevents":
            cols.append("amount")
        df = read_filtered(mimic_dir / f"icu/{table}.csv.gz", cols, set(groups),
                           ["starttime", "endtime"])
        df = df[df["stay_id"].isin(stay_ids) & (df["statusdescription"] != "Rewritten")]
        parts.append(df)
    tr = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) \
        else pd.DataFrame(columns=["stay_id", "starttime", "endtime", "itemid", "amount"])
    tr["group"] = tr["itemid"].map(groups)
    tr["label"] = tr["itemid"].map(labels).fillna(tr["itemid"].astype(str))
    return tr


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def _style(ax, title):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=9, color=INK, fontweight="bold", pad=3)


def _events(axes, stay, cfg, x_max) -> list:
    """Vertical reference lines on every panel; returns legend handles."""
    marks = [(cfg.timing["first_prediction_hour"], MUTED, ":", "predictions start (hour 4)")]
    if "vaso_event_hour" in stay and pd.notna(stay["vaso_event_hour"]):
        marks.append((stay["vaso_event_hour"], INK, "--", "first vasopressor start"))
    if "mortality_event_hour" in stay and pd.notna(stay["mortality_event_hour"]) \
            and stay["mortality_event_hour"] <= x_max:
        marks.append((stay["mortality_event_hour"], INK, "-", "death"))
    for ax in axes:
        for x, c, ls, _ in marks:
            ax.axvline(x, color=c, linestyle=ls, linewidth=1.2, zorder=1)
    return [Line2D([], [], color=c, linestyle=ls, linewidth=1.5, label=label)
            for _, c, ls, label in marks]


def plot_stay(stay: pd.Series, hourly: pd.DataFrame, treatments: pd.DataFrame,
              cfg: DataConfig, lab_stats: pd.DataFrame, out: Path) -> Path:
    h = hourly[hourly["stay_id"] == stay["stay_id"]].set_index("hour")
    tr = treatments[treatments["stay_id"] == stay["stay_id"]].copy()
    x_max = float(stay["los_hours"])
    observed = h.index[h[cfg.measured_variables].notna().any(axis=1)]
    x_min = min(float(observed.min()) if len(observed) else 0.0, 0.0) - 1  # trim empty pre-ICU hours
    labs = [v for v in cfg.labs if v in h and h[v].notna().any()]
    flag_labels = {"ventilated": "Ventilated (settings)", "arterial_line": "Arterial line (readings)"}
    for col, label in flag_labels.items():  # real-time signals computed in the hourly table
        if col in h and (h[col] == 1).any():
            on = h.index[h[col] == 1]
            runs = np.split(on, np.flatnonzero(np.diff(on) != 1) + 1)
            tr = pd.concat([tr, pd.DataFrame({
                "stay_id": stay["stay_id"], "group": col, "label": label,
                "starttime": [stay["intime"] + pd.Timedelta(hours=int(r[0])) for r in runs],
                "endtime": [stay["intime"] + pd.Timedelta(hours=int(r[-1]) + 1) for r in runs]})],
                ignore_index=True)
    tr_rows = list(dict.fromkeys(tr.sort_values(["group", "label"])["label"])) if len(tr) else []

    heights = [1.0] * len(VITAL_PANELS) + [max(len(labs), 1) * 0.28 + 0.4,
                                          max(len(tr_rows), 1) * 0.28 + 0.4]
    fig, axes = plt.subplots(len(heights), 1, sharex=True, figsize=(11, sum(heights) * 1.05 + 1),
                             gridspec_kw={"height_ratios": heights, "hspace": 0.55})
    fig.patch.set_facecolor(SURFACE)

    # --- vitals: one scale per panel; line through measured hours + dots -----
    for ax, (title, series) in zip(axes, VITAL_PANELS):
        _style(ax, title)
        present = [(c, lab, col) for c, lab, col in series if c in h and h[c].notna().any()]
        for c, lab, col in present:
            s = h[c].dropna()
            ax.plot(s.index + 0.5, s.values, color=col, linewidth=2, label=lab, zorder=3)
            ax.scatter(s.index + 0.5, s.values, s=10, color=col, zorder=4)
        if len(present) > 1:
            ax.legend(loc="upper right", fontsize=7, frameon=False, ncol=len(present),
                      labelcolor=INK2)
        if not present:
            ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center",
                    va="center", fontsize=8, color=MUTED)
            ax.set_yticks([])

    # --- labs: dot per result, colour = z-score vs cohort, value written ------
    ax = axes[len(VITAL_PANELS)]
    _style(ax, "Lab results (colour: low → high vs. all patients; value shown)")
    ax.grid(False)
    norm = Normalize(-3, 3)
    for i, v in enumerate(labs):
        s = h[v].dropna()
        sd = lab_stats.loc[v, "std"]
        z = (s - lab_stats.loc[v, "mean"]) / sd if pd.notna(sd) and sd > 0 else s * 0  # neutral
        ax.scatter(s.index + 0.5, np.full(len(s), i), c=DIVERGING(norm(z.values)), s=60,
                   edgecolors=SURFACE, linewidths=1.5, zorder=3)
        for x, val in zip(s.index, s.values):
            ax.annotate(f"{val:.3g}", (x + 0.5, i), xytext=(0, 6), textcoords="offset points",
                        fontsize=6, color=INK2, ha="center")
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs, fontsize=8, color=INK2)
    ax.set_ylim(-0.7, max(len(labs), 1) - 0.1)
    if not labs:
        ax.text(0.5, 0.5, "no lab results", transform=ax.transAxes, ha="center", fontsize=8,
                color=MUTED)

    # --- treatments: bar per record (start -> end); fluids labelled in mL ----
    ax = axes[-1]
    _style(ax, "Treatments & lines (context; model inputs only if their group is enabled)")
    ax.grid(False)
    intime = stay["intime"]
    for _, r in tr.iterrows():
        i = tr_rows.index(r["label"])
        s = (r["starttime"] - intime) / pd.Timedelta(hours=1)
        e = (r["endtime"] - intime) / pd.Timedelta(hours=1) if pd.notna(r["endtime"]) else s + 0.25
        ax.broken_barh([(s, max(e - s, 0.25))], (i - 0.3, 0.6),
                       color=TREATMENT_COLOURS.get(r["group"], MUTED), zorder=3)
    ax.set_yticks(range(len(tr_rows)))
    ax.set_yticklabels(tr_rows, fontsize=8, color=INK2)
    ax.set_ylim(-0.7, max(len(tr_rows), 1) - 0.3)
    if not tr_rows:
        ax.text(0.5, 0.5, "no recorded treatments of interest", transform=ax.transAxes,
                ha="center", fontsize=8, color=MUTED)

    for a in axes:
        a.axvspan(x_min, 0, color=GRID, alpha=0.5, zorder=0, linewidth=0)
    handles = _events(axes, stay, cfg, x_max)
    if x_min < -1:
        handles.append(Patch(facecolor=GRID, edgecolor="none", label="before ICU (labs only)"))
    # small legend box for the reference lines, above the first panel
    axes[0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.22), ncol=len(handles),
                   fontsize=8, frameon=True, framealpha=1, facecolor=SURFACE, edgecolor=AXIS,
                   labelcolor=INK2, handlelength=2.6, borderpad=0.5, columnspacing=1.6)
    axes[-1].set_xlim(x_min, x_max)
    axes[-1].set_xlabel("hours since ICU admission", fontsize=9, color=INK2)

    death = stay.get("mortality_event_hour")
    outcome = ("died in ICU" if pd.notna(death) and death <= x_max else
               f"died {death - x_max:.0f} h after ICU discharge" if pd.notna(death) else
               "no death counted (alive, or died > "
               f"{cfg.outcomes['mortality'].get('max_hours_after_discharge')} h after ICU discharge)"
               if "mortality" in cfg.outcomes else "survived")
    fig.suptitle(f"ICU stay timeline  ·  {stay['first_careunit']}  ·  age {stay['age']:.0f}, "
                 f"{'male' if stay['sex_male'] == 1 else 'female'}  ·  {x_max:.0f} h in ICU  ·  "
                 f"{outcome}", x=0.125, ha="left", fontsize=11, color=INK, y=1.01)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"timeline_{stay['stay_id']}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def pick_stays(stays: pd.DataFrame, stay_ids, sample: int, with_event: str, seed: int):
    if stay_ids:
        return stays[stays["stay_id"].isin(stay_ids)]
    pool = stays
    if with_event != "any":
        col = f"{with_event}_event_hour"
        pool = stays[stays[col].notna() & (stays[col] >= 0)] if with_event != "none" else \
            stays[stays[[c for c in stays if c.endswith("_event_hour")]].isna().all(axis=1)]
    return pool.sample(n=min(sample, len(pool)), random_state=seed)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mimic-dir", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="output folder of build_dataset")
    p.add_argument("--stay-id", type=int, action="append", default=[])
    p.add_argument("--sample", type=int, default=3)
    p.add_argument("--with-event", default="any", help="vaso | mortality | none | any")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data/figures"))
    a = p.parse_args()

    cfg, stays, hourly = load_processed(a.data)
    chosen = pick_stays(stays, a.stay_id, a.sample, a.with_event, a.seed)
    lab_stats = hourly[cfg.labs].agg(["mean", "std"]).T
    treatments = load_treatment_intervals(a.mimic_dir, set(chosen["stay_id"]), cfg)
    for _, stay in chosen.iterrows():
        plot_stay(stay, hourly, treatments, cfg, lab_stats, a.out)
    print(f"wrote {len(chosen)} figure(s) to {a.out}/ (patient-level: keep within the team)")


if __name__ == "__main__":
    main()
