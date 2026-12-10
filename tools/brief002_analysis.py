"""brief002_analysis.py - pre-registered analysis of BRIEF-002 Step B (BASE vs DEP k=10).

Statistical unit = the SEED (one run). Seeds 11..20, paired founders across conditions.

Outcomes are averaged over the LAST 20% of each run (time >= 0.8 * duration), as in BRIEF-001
(``brief001_analysis.window_summary``; the same missing-data rule: a run that went extinct before the
window, or is not "complete", has a MISSING outcome and is listed, never silently dropped).

PRIMARY (fixed in the brief before Step B data existed)
  single-segment share, DEP vs BASE:
    exact two-sided paired sign-flip test on the mean paired difference (all 2^n patterns),
    alpha 0.05 (one planned comparison; the original two-comparison plan used 0.025 - both reported),
    Cliff's delta (DEP vs BASE) with a paired bootstrap 95% CI (10000 resamples, seed 20261209).
SECONDARY (exploratory, labelled so): mean path length, mean net displacement, mean limb count,
  class shares, population, per-quadrant population. Same test, reported without a significance claim.

Usage:
  venv\\Scripts\\python.exe tools\\brief002_analysis.py --root data\\experiments\\BRIEF-002 --out results\\BRIEF-002
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import brief001_analysis as b1  # noqa: E402

BASE_LABEL: str = "BASE"
DEP_LABEL: str = "DEP_k10"
ALPHA: float = 0.05                 # one planned comparison (Step B scope approved 2026-12-09)
ALPHA_ORIGINAL: float = 0.025       # the original plan (2 comparisons, Bonferroni) - reported for honesty
PRIMARY: Tuple[str, str] = ("single_segment_share", "Single-segment share")
SECONDARY: Tuple[Tuple[str, str], ...] = (
    ("mean_path_length", "Mean path length of living creatures (px)"),
    ("mean_net_displacement", "Mean net displacement of living creatures (px)"),
    ("mean_limb_count", "Mean limb count"),
    ("population", "Population"),
) + tuple((c, f"Class share: {c[6:]}") for c in b1.SHARE_COLUMNS)
EXTRA_WINDOW_COLUMNS: Tuple[str, ...] = ("mean_path_length", "mean_net_displacement")

# Colours (validated categorical pair, light surface): BASE = slot 1 blue, DEP = slot 2 orange.
COLOUR = {BASE_LABEL: "#257de0", DEP_LABEL: "#f47230"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


def extra_window_means(ts: pd.DataFrame, duration: float, missing: bool) -> Dict[str, float]:
    """Window means of columns that BRIEF-001's window_summary does not average."""
    start = b1.WINDOW_FRACTION * duration
    snaps = ts[ts["row_kind"] == "snapshot"] if "row_kind" in ts.columns else ts
    window = snaps[(snaps["time"] >= start) & (snaps["population"] > 0)]
    return {c: (float("nan") if missing or c not in window.columns else float(window[c].mean()))
            for c in EXTRA_WINDOW_COLUMNS}


def load(root: Path) -> Tuple[pd.DataFrame, Dict[Tuple[str, int], pd.DataFrame]]:
    summary, series = b1.load_runs(root)
    if summary.empty:
        raise RuntimeError(f"no runs found under {root}")
    extra = []
    for _, row in summary.iterrows():
        ts = series.get((row["condition"], int(row["seed"])))
        if ts is None:
            extra.append({c: float("nan") for c in EXTRA_WINDOW_COLUMNS})
        else:
            extra.append(extra_window_means(ts, float(row["duration"]), bool(row["primary_missing"])))
    return pd.concat([summary.reset_index(drop=True), pd.DataFrame(extra)], axis=1), series


def paired(summary: pd.DataFrame, column: str) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Seeds where both BASE and DEP have a finite value; (seeds, dep, base)."""
    dep = summary[summary["condition"] == DEP_LABEL].set_index("seed")
    base = summary[summary["condition"] == BASE_LABEL].set_index("seed")
    seeds = [s for s in sorted(set(dep.index) & set(base.index))
             if column in dep.columns and np.isfinite(float(dep.at[s, column])) and np.isfinite(float(base.at[s, column]))]
    return seeds, np.array([float(dep.at[s, column]) for s in seeds]), np.array([float(base.at[s, column]) for s in seeds])


def test(summary: pd.DataFrame, column: str) -> Dict[str, object]:
    seeds, x, y = paired(summary, column)
    d = x - y
    lo, hi = b1.bootstrap_cliffs_ci(x, y)
    return {
        "column": column, "n_pairs": len(seeds), "seeds": seeds,
        "mean_dep": float(x.mean()) if len(x) else math.nan, "mean_base": float(y.mean()) if len(y) else math.nan,
        "mean_diff_dep_minus_base": float(d.mean()) if len(d) else math.nan,
        "median_diff": float(np.median(d)) if len(d) else math.nan,
        "pairs_dep_lower": int(np.sum(d < 0)), "pairs_dep_higher": int(np.sum(d > 0)),
        "p_sign_flip": b1.sign_flip_test(d), "cliffs_delta_dep_vs_base": b1.cliffs_delta(x, y),
        "ci_low": lo, "ci_high": hi,
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_paired(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seeds, dep, base = paired(summary, PRIMARY[0])
    fig, ax = plt.subplots(figsize=(4.4, 3.6), dpi=200)
    for s, b, d in zip(seeds, base, dep):
        ax.plot([0, 1], [b, d], color="#b0b0b0", lw=1.2, zorder=1)
    ax.scatter(np.zeros(len(base)), base, s=40, color=COLOUR[BASE_LABEL], edgecolor="white", lw=1.5, zorder=2)
    ax.scatter(np.ones(len(dep)), dep, s=40, color=COLOUR[DEP_LABEL], edgecolor="white", lw=1.5, zorder=2)
    ax.set_xticks([0, 1], ["BASE\n(normal food)", "DEP k=10\n(slow local regrowth)"], color=TEXT_PRIMARY)
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("single-segment share\n(last 20% of run)", color=TEXT_SECONDARY, fontsize=9)
    ax.set_title(f"Single-segment share per seed ({len(seeds)} paired seeds)", color=TEXT_PRIMARY, fontsize=10)
    _style(ax)
    fig.text(0.01, 0.01, "Each grey line = one seed (same founders in both worlds). 2400 simulated s.",
             color=TEXT_SECONDARY, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_over_time(series: Dict[Tuple[str, int], pd.DataFrame], column: str, ylabel: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    for label in (BASE_LABEL, DEP_LABEL):
        pivot = b1._time_pivot(series, label, column)
        if pivot.empty:
            continue
        for seed in pivot.columns:
            ax.plot(pivot.index, pivot[seed], color=COLOUR[label], lw=0.6, alpha=0.25)
        mean = pivot.mean(axis=1)
        ax.plot(mean.index, mean.values, color=COLOUR[label], lw=2)
        ax.annotate("BASE" if label == BASE_LABEL else "DEP k=10", (mean.index[-1], mean.values[-1]),
                    xytext=(6, 0), textcoords="offset points", color=TEXT_PRIMARY, fontsize=9, va="center")
    ax.axvspan(0.8 * 2400, 2400, color="#f2f2f2", zorder=0)
    ax.set_xlabel("simulated time (s)", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    ax.set_title(f"{ylabel} over time (thin = one seed, thick = mean; shaded = analysis window)",
                 color=TEXT_PRIMARY, fontsize=9)
    ax.set_xlim(0, 2400 * 1.1)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _f(v: float, digits: int = 3) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{digits}f}"


def analyse(root: Path, out: Path) -> dict:
    summary, series = load(root)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "runs_summary.csv", index=False, lineterminator="\n")
    primary = test(summary, PRIMARY[0])
    secondary = {c: test(summary, c) for c, _ in SECONDARY}
    extinct = {lab: int(summary[(summary["condition"] == lab)]["extinct"].fillna(False).astype(bool).sum())
               for lab in (BASE_LABEL, DEP_LABEL)}
    missing = summary[summary["primary_missing"].astype(bool)]["run"].tolist()
    status = summary[["run", "status"]].to_dict("records")
    result = {"primary": primary, "secondary_exploratory": secondary, "extinctions": extinct,
              "runs_with_missing_primary": missing, "run_status": status,
              "alpha": ALPHA, "alpha_original_plan": ALPHA_ORIGINAL}
    (out / "results.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    plot_paired(summary, out / "primary_paired.png")
    plot_over_time(series, "single_segment_share", "single-segment share", out / "single_segment_share_over_time.png")
    plot_over_time(series, "mean_net_displacement", "mean net displacement (px)", out / "net_displacement_over_time.png")
    plot_over_time(series, "mean_limb_count", "mean limb count", out / "limb_count_over_time.png")
    plot_over_time(series, "population", "population", out / "population_over_time.png")

    p = primary["p_sign_flip"]
    lines = [
        "# BRIEF-002 Step B - results (BASE vs DEP k=10)", "",
        f"Seeds 11-20, 2400 simulated s, paired founders. Unit = seed. Window = last 20% of each run.", "",
        "## Primary: single-segment share (DEP vs BASE)",
        f"- n pairs: {primary['n_pairs']} (missing: {missing or 'none'})",
        f"- mean BASE {_f(primary['mean_base'])}, mean DEP {_f(primary['mean_dep'])}, "
        f"mean paired difference {_f(primary['mean_diff_dep_minus_base'])}, median {_f(primary['median_diff'])}",
        f"- DEP lower in {primary['pairs_dep_lower']} of {primary['n_pairs']} pairs",
        f"- exact paired sign-flip p = {_f(p, 4)} (alpha {ALPHA}; original plan {ALPHA_ORIGINAL}): "
        f"{'significant' if p < ALPHA else 'not significant'} at {ALPHA}, "
        f"{'significant' if p < ALPHA_ORIGINAL else 'not significant'} at {ALPHA_ORIGINAL}",
        f"- Cliff's delta (DEP vs BASE) {_f(primary['cliffs_delta_dep_vs_base'])}, "
        f"95% paired bootstrap CI [{_f(primary['ci_low'])}, {_f(primary['ci_high'])}]", "",
        "## Secondary (exploratory, no significance claim)",
        "| outcome | BASE | DEP | DEP lower / higher (pairs) | p (sign-flip) | Cliff's delta |",
        "|---|---|---|---|---|---|",
    ]
    for c, title in SECONDARY:
        t = secondary[c]
        lines.append(f"| {title} | {_f(t['mean_base'])} | {_f(t['mean_dep'])} | {t['pairs_dep_lower']} / "
                     f"{t['pairs_dep_higher']} | {_f(t['p_sign_flip'], 4)} | {_f(t['cliffs_delta_dep_vs_base'])} |")
    lines += ["", f"Extinctions: BASE {extinct[BASE_LABEL]}, DEP {extinct[DEP_LABEL]}.", ""]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="BRIEF-002 Step B analysis")
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "experiments" / "BRIEF-002")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "BRIEF-002")
    args = parser.parse_args(argv)
    analyse(args.root, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
