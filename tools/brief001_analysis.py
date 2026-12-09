"""brief001_analysis.py - pre-registered analysis of BRIEF-001 (HET vs CTRL), numpy only.

Statistical unit = the SEED (one run), never the individual creature.

Per run, outcomes are averaged over the LAST 20% of the planned duration (time >= 0.8 * duration),
each living snapshot weighted equally:
  PRIMARY (fixed before seeing data)
    1. mean limb count            (column mean_limb_count)
    2. single-segment share       (column single_segment_share)
    3. class-share vector         (share_limbs .. share_generalist, 6 numbers)
  EXPLORATORY (not pre-registered): trait z-means, per-quadrant population.

A run that went extinct before the window, has no living snapshot in it, or is missing / not
"complete" has MISSING primary outcomes. Such runs are listed, never silently dropped.

Tests (paired by seed; only seeds where both conditions are non-missing):
  * scalar outcomes: exact two-sided sign-flip permutation test on the mean paired difference
    (all 2^n sign patterns); mean and median paired difference; Cliff's delta (HET vs CTRL) with a
    bootstrap 95% CI (10000 resamples of seed pairs, rng seed 20261209, percentile method).
  * class vector: statistic = Euclidean distance between the two conditions' mean share vectors;
    exact permutation by swapping the condition labels within each seed pair (2^n patterns).
  * extinction: counts per condition and a two-sided Fisher exact test (pure Python).

Usage:
  venv\\Scripts\\python.exe tools\\brief001_analysis.py [--out data/experiments/BRIEF-001]
Outputs go to <out>/analysis/.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analytics  # noqa: E402

# --------------------------------------------------------------------------- #
# Fixed analysis constants (decided before seeing data)
# --------------------------------------------------------------------------- #

CONDITIONS: Tuple[str, str] = ("HET", "CTRL")
WINDOW_FRACTION: float = 0.8          # window = time >= 0.8 * duration (last 20% of the run)
BOOTSTRAP_RESAMPLES: int = 10000      # bootstrap resamples for the Cliff's delta CI
BOOTSTRAP_SEED: int = 20261209        # fixed RNG seed for the bootstrap (reproducible CI)
ALPHA: float = 0.05                   # family-wise significance level
N_PRIMARY: int = 3                    # number of pre-registered primary outcomes
PRIMARY_ALPHA: float = ALPHA / N_PRIMARY   # Bonferroni threshold (0.0167), the OFFICIAL criterion for
                                           # primary outcomes (decided by the user before seeing data)
MAX_EXACT_PAIRS: int = 20             # 2^20 patterns is the most we enumerate exactly
DEFAULT_OUT: Path = ROOT / "data" / "experiments" / "BRIEF-001"

CLASS_KEYS: Tuple[str, ...] = tuple(analytics.CLASSES)
SHARE_COLUMNS: Tuple[str, ...] = tuple(f"share_{k}" for k in CLASS_KEYS)
SCALAR_PRIMARY: Tuple[Tuple[str, str], ...] = (
    ("mean_limb_count", "Mean limb count"),
    ("single_segment_share", "Single-segment share"),
)
Z_COLUMNS: Tuple[str, ...] = tuple(f"z_{n}" for n in analytics.TRAIT_NAMES)
QUADRANT_LABELS: Tuple[str, ...] = ("TL", "TR", "BL", "BR")


# --------------------------------------------------------------------------- #
# Statistics (pure functions, unit-tested)
# --------------------------------------------------------------------------- #


def sign_flip_test(diffs: Sequence[float]) -> float:
    """Exact two-sided sign-flip permutation p-value for the mean of paired differences.

    Enumerates all 2^n sign patterns; p = share of patterns whose |mean| >= observed |mean|
    (the observed pattern is included, so p >= 2^-n). NaN for n == 0.
    """
    d = np.asarray(diffs, dtype=float)
    n = d.size
    if n == 0:
        return float("nan")
    if n > MAX_EXACT_PAIRS:
        raise ValueError(f"exact enumeration limited to {MAX_EXACT_PAIRS} pairs, got {n}")
    if not np.all(np.isfinite(d)):
        raise ValueError("differences must be finite")
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    stats = np.abs(signs @ d) / n
    observed = abs(d.mean())
    return float(np.mean(stats >= observed - 1e-12 * max(1.0, observed)))


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Cliff's delta = P(X > Y) - P(X < Y) over all pairs (x_i, y_j); range -1..1."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (a.size * b.size))


def bootstrap_cliffs_ci(x: Sequence[float], y: Sequence[float], resamples: int = BOOTSTRAP_RESAMPLES,
                        seed: int = BOOTSTRAP_SEED, level: float = 0.95) -> Tuple[float, float]:
    """Percentile bootstrap CI of Cliff's delta, resampling SEED PAIRS (x[i], y[i]) with replacement."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if a.size != b.size:
        raise ValueError("paired bootstrap needs x and y of equal length")
    n = a.size
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    values = np.empty(resamples)
    for k in range(resamples):
        idx = rng.integers(0, n, size=n)
        values[k] = cliffs_delta(a[idx], b[idx])
    tail = (1.0 - level) / 2.0
    return float(np.quantile(values, tail)), float(np.quantile(values, 1.0 - tail))


def paired_vector_permutation_test(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Distance between mean vectors of two paired groups and its exact permutation p-value.

    ``x`` and ``y`` are (n_pairs, k) arrays (row i of x is paired with row i of y). The labels are
    swapped within pairs in all 2^n ways; p = share of patterns with distance >= observed.
    Returns (observed distance, p). NaN for n == 0.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError(f"x and y must be equal-shape 2-D arrays, got {x.shape} and {y.shape}")
    n = x.shape[0]
    if n == 0:
        return float("nan"), float("nan")
    if n > MAX_EXACT_PAIRS:
        raise ValueError(f"exact enumeration limited to {MAX_EXACT_PAIRS} pairs, got {n}")
    d = x - y                               # swapping labels in pair i flips the sign of d[i]
    observed = float(np.linalg.norm(d.mean(axis=0)))
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    dists = np.linalg.norm(signs @ d / n, axis=1)
    return observed, float(np.mean(dists >= observed - 1e-12 * max(1.0, observed)))


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p for the 2x2 table [[a, b], [c, d]] (pure Python, hypergeometric).

    p = sum of probabilities of all tables with the same margins that are no more likely than the
    observed one (the usual definition, with a small relative tolerance for ties).
    """
    if min(a, b, c, d) < 0:
        raise ValueError("table entries must be >= 0")
    row1, row2, col1 = a + b, c + d, a + c
    n = row1 + row2
    if n == 0:
        return 1.0
    denom = math.comb(n, col1)

    def prob(k: int) -> float:
        return math.comb(row1, k) * math.comb(row2, col1 - k) / denom

    p_obs = prob(a)
    low, high = max(0, col1 - row2), min(row1, col1)
    total = sum(prob(k) for k in range(low, high + 1) if prob(k) <= p_obs * (1.0 + 1e-7))
    return float(min(1.0, total))


# --------------------------------------------------------------------------- #
# Loading and per-seed summaries
# --------------------------------------------------------------------------- #


def window_summary(timeseries: pd.DataFrame, duration: float, extinct_at: Optional[float]) -> Dict[str, object]:
    """Window means of every outcome for one run (see module docstring for the missing-data rule).

    Returns a flat dict: n_window_snapshots, extinct, primary_missing, and one value per column
    (NaN when missing).
    """
    start = WINDOW_FRACTION * duration
    ts = timeseries
    if "row_kind" in ts.columns:
        ts = ts[ts["row_kind"] == "snapshot"]
    window = ts[(ts["time"] >= start) & (ts["population"] > 0)]
    extinct = extinct_at is not None
    out: Dict[str, object] = {"window_start": start, "n_window_snapshots": int(len(window)), "extinct": extinct}
    missing = len(window) == 0 or (extinct and extinct_at < start)
    out["primary_missing"] = bool(missing)
    columns = [c for c, _ in SCALAR_PRIMARY] + list(SHARE_COLUMNS) + list(Z_COLUMNS) + ["population"]
    for col in columns:
        if missing or col not in window.columns:
            out[col] = float("nan")
        else:
            out[col] = float(window[col].mean())
    return out


def quadrant_window_means(timeseries: pd.DataFrame, duration: float, quadrants: Dict[str, str],
                          missing: bool) -> Dict[str, float]:
    """EXPLORATORY: window mean population in each quadrant, keyed pop_TL..pop_BR."""
    start = WINDOW_FRACTION * duration
    ts = timeseries
    if "row_kind" in ts.columns:
        ts = ts[ts["row_kind"] == "snapshot"]
    window = ts[(ts["time"] >= start) & (ts["population"] > 0)]
    out = {}
    for label in QUADRANT_LABELS:
        col = f"pop_{quadrants.get(label, '')}"
        out[f"pop_{label}"] = (float("nan") if missing or col not in window.columns
                               else float(window[col].fillna(0).mean()))
    return out


def load_runs(out_root: Path) -> Tuple[pd.DataFrame, Dict[Tuple[str, int], pd.DataFrame]]:
    """One summary row per run folder found (including failed / incomplete ones) + their timeseries."""
    rows: List[dict] = []
    series: Dict[Tuple[str, int], pd.DataFrame] = {}
    for run_dir in sorted(p for p in out_root.iterdir() if p.is_dir() and "_seed" in p.name):
        condition, _, seed_text = run_dir.name.partition("_seed")
        try:
            seed = int(seed_text)
        except ValueError:
            continue
        row: Dict[str, object] = {"condition": condition, "seed": seed, "run": run_dir.name}
        meta_path = run_dir / "metadata.json"
        ts_path = run_dir / "timeseries.csv"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        status = meta.get("status", "unknown") if meta else "no_metadata"
        row["status"] = status
        if meta is None or status != "complete" or not ts_path.exists():
            row.update({"extinct": float("nan"), "primary_missing": True})
            rows.append(row)
            continue
        ts = pd.read_csv(ts_path)
        series[(condition, seed)] = ts
        duration = float(meta["duration"])
        row.update({"duration": duration, "extinct_at": meta.get("extinct_at"),
                    "time_at_cap_seconds": meta.get("time_at_cap_seconds"),
                    "births": meta.get("counters", {}).get("births"),
                    "deaths_numerical_error": meta.get("counters", {}).get("deaths_numerical_error"),
                    "git_commit": meta.get("git", {}).get("commit"), "git_dirty": meta.get("git", {}).get("dirty")})
        summary = window_summary(ts, duration, meta.get("extinct_at"))
        row.update(summary)
        row.update(quadrant_window_means(ts, duration, meta.get("quadrants", {}), bool(summary["primary_missing"])))
        rows.append(row)
    return pd.DataFrame(rows), series


def paired_arrays(summary: pd.DataFrame, columns: Sequence[str]) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Seeds where BOTH conditions have non-missing values for ``columns``; HET and CTRL arrays."""
    seeds_h = summary[summary["condition"] == "HET"].set_index("seed")
    seeds_c = summary[summary["condition"] == "CTRL"].set_index("seed")
    common = sorted(set(seeds_h.index) & set(seeds_c.index))
    keep: List[int] = []
    for s in common:
        ok = all(c in seeds_h.columns and c in seeds_c.columns
                 and np.isfinite(float(seeds_h.at[s, c])) and np.isfinite(float(seeds_c.at[s, c])) for c in columns)
        if ok:
            keep.append(s)
    h = np.array([[float(seeds_h.at[s, c]) for c in columns] for s in keep]).reshape(len(keep), len(columns))
    c_ = np.array([[float(seeds_c.at[s, c]) for c in columns] for s in keep]).reshape(len(keep), len(columns))
    return keep, h, c_


def scalar_test(summary: pd.DataFrame, column: str) -> Dict[str, object]:
    seeds, h, c = paired_arrays(summary, [column])
    x, y = h[:, 0], c[:, 0]
    d = x - y
    lo, hi = bootstrap_cliffs_ci(x, y)
    return {
        "n_pairs": len(seeds), "seeds": seeds,
        "mean_het": float(x.mean()) if len(x) else float("nan"),
        "mean_ctrl": float(y.mean()) if len(y) else float("nan"),
        "mean_diff": float(d.mean()) if len(d) else float("nan"),
        "median_diff": float(np.median(d)) if len(d) else float("nan"),
        "p_sign_flip": sign_flip_test(d),
        "cliffs_delta": cliffs_delta(x, y), "ci_low": lo, "ci_high": hi,
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #


def _time_pivot(series: Dict[Tuple[str, int], pd.DataFrame], condition: str, column: str) -> pd.DataFrame:
    """Rows = time (rounded to 0.1 s), columns = seed, values = column (snapshots only)."""
    frames = []
    for (cond, seed), ts in sorted(series.items()):
        if cond != condition or column not in ts.columns:
            continue
        snap = ts[ts["row_kind"] == "snapshot"] if "row_kind" in ts.columns else ts
        frames.append(pd.Series(snap[column].to_numpy(), index=np.round(snap["time"].to_numpy(), 1), name=seed))
    if not frames:
        return pd.DataFrame()
    frames = [f[~f.index.duplicated(keep="last")] for f in frames]
    return pd.concat(frames, axis=1).sort_index()


def make_plots(series: Dict[Tuple[str, int], pd.DataFrame], out_dir: Path) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    condition_colors = {"HET": "tab:orange", "CTRL": "tab:gray"}
    written: List[str] = []
    for column, title, fname in (("mean_limb_count", "Mean limb count", "mean_limbs_over_time.png"),
                                 ("single_segment_share", "Single-segment share", "single_segment_share_over_time.png")):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for cond in CONDITIONS:
            piv = _time_pivot(series, cond, column)
            if piv.empty:
                continue
            for seed in piv.columns:
                ax.plot(piv.index, piv[seed], color=condition_colors[cond], linewidth=0.6, alpha=0.4)
            ax.plot(piv.index, piv.mean(axis=1, skipna=True), color=condition_colors[cond], linewidth=2.5,
                    label=f"{cond} (mean of {piv.shape[1]} seeds)")
        ax.set_xlabel("simulated time (s)")
        ax.set_ylabel(title)
        ax.set_title(f"{title}: thin = one seed, thick = mean over available seeds")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=120)
        plt.close(fig)
        written.append(fname)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    colors = [tuple(v / 255 for v in analytics.CLASSES[k][1]) for k in CLASS_KEYS]
    labels = [analytics.CLASSES[k][0] for k in CLASS_KEYS]
    for ax, cond in zip(axes, CONDITIONS):
        pivots = [_time_pivot(series, cond, col) for col in SHARE_COLUMNS]
        if any(p.empty for p in pivots):
            ax.set_title(f"{cond}: no data")
            continue
        means = [p.mean(axis=1, skipna=True).fillna(0.0) for p in pivots]
        ax.stackplot(means[0].index, *[m.to_numpy() for m in means], colors=colors, labels=labels)
        ax.set_title(f"{cond}: class shares (mean over seeds)")
        ax.set_xlabel("simulated time (s)")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("share of living population")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "class_shares_stacked.png", dpi=120)
    plt.close(fig)
    written.append("class_shares_stacked.png")
    return written


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _fmt(v: float, digits: int = 3) -> str:
    return "NaN" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"


def analyse(out_root: Path) -> Path:
    """Run the full analysis; returns the path of results.md."""
    if not out_root.is_dir():
        raise FileNotFoundError(f"no experiment folder at {out_root}")
    summary, series = load_runs(out_root)
    if summary.empty:
        raise RuntimeError(f"no run folders found in {out_root}")
    out_dir = out_root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.sort_values(["condition", "seed"]).to_csv(out_dir / "summary_per_seed.csv", index=False,
                                                      lineterminator="\n")

    lines: List[str] = ["# BRIEF-001 results: HET vs CTRL", ""]
    lines.append("Statistical unit = seed (one run). Window = last 20% of the planned duration "
                 f"(time >= {WINDOW_FRACTION} x duration); each living snapshot in the window weighted equally.")
    lines.append(f"Official criterion for the {N_PRIMARY} primary outcomes: Bonferroni-corrected alpha = "
                 f"{ALPHA} / {N_PRIMARY} = {PRIMARY_ALPHA:.4f}. Raw p-values are reported as they are.")
    lines.append("")
    commits = sorted({str(c) for c in summary.get("git_commit", pd.Series(dtype=str)).dropna()})
    dirty = bool(summary.get("git_dirty", pd.Series(dtype=bool)).fillna(False).astype(bool).any())
    lines.append(f"Git commit(s): {', '.join(commits) or 'unknown'}; dirty tree in any run: {dirty}")
    lines.append("")

    lines.append("## Runs")
    for cond in CONDITIONS:
        sub = summary[summary["condition"] == cond]
        complete = int((sub["status"] == "complete").sum())
        lines.append(f"- {cond}: {len(sub)} run folders, {complete} complete")
    problems = summary[summary["primary_missing"].astype(bool)]
    if problems.empty:
        lines.append("- Missing primary outcomes: none")
    else:
        lines.append("- Runs with MISSING primary outcomes (kept in the table, not dropped):")
        for _, r in problems.sort_values(["condition", "seed"]).iterrows():
            lines.append(f"  - {r['run']}: status={r['status']}, extinct_at={r.get('extinct_at')}")
    lines.append("")

    lines.append("## Extinction")
    ext: Dict[str, Tuple[int, int]] = {}
    for cond in CONDITIONS:
        sub = summary[(summary["condition"] == cond) & (summary["status"] == "complete")]
        ext[cond] = (int(sub["extinct"].astype(bool).sum()), len(sub))
        lines.append(f"- {cond}: {ext[cond][0]} of {ext[cond][1]} complete runs went extinct")
    (eh, nh), (ec, nc) = ext["HET"], ext["CTRL"]
    p_fisher = fisher_exact_two_sided(eh, nh - eh, ec, nc - ec)
    lines.append(f"- Fisher exact test (two-sided): p = {_fmt(p_fisher, 4)}")
    lines.append("")

    lines.append("## Primary outcomes (pre-registered)")
    lines.append("Scalar outcomes: exact sign-flip permutation test on paired differences (HET - CTRL); "
                 "Cliff's delta (HET vs CTRL) with paired bootstrap 95% CI "
                 f"({BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED}).")
    lines.append("")
    for column, title in SCALAR_PRIMARY:
        res = scalar_test(summary, column)
        lines.append(f"### {title}")
        lines.append(f"- n pairs = {res['n_pairs']} (seeds {res['seeds']})")
        lines.append(f"- mean HET = {_fmt(res['mean_het'])}, mean CTRL = {_fmt(res['mean_ctrl'])}")
        lines.append(f"- paired difference HET - CTRL: mean = {_fmt(res['mean_diff'])}, "
                     f"median = {_fmt(res['median_diff'])}")
        lines.append(f"- sign-flip p = {_fmt(res['p_sign_flip'], 4)}")
        lines.append(f"- Cliff's delta = {_fmt(res['cliffs_delta'])} "
                     f"(95% CI {_fmt(res['ci_low'])} .. {_fmt(res['ci_high'])})")
        lines.append(_plain_statement(title, res["p_sign_flip"], res["n_pairs"], PRIMARY_ALPHA))
        lines.append("")

    seeds, h, c = paired_arrays(summary, SHARE_COLUMNS)
    dist, p_vec = paired_vector_permutation_test(h, c)
    lines.append("### Class-share vector")
    lines.append(f"- n pairs = {len(seeds)} (seeds {seeds})")
    lines.append("- statistic: Euclidean distance between mean share vectors; exact permutation by swapping "
                 "condition labels within each seed pair")
    if len(seeds):
        lines.append("- mean shares HET:  " + ", ".join(f"{k} {v:.3f}" for k, v in zip(CLASS_KEYS, h.mean(axis=0))))
        lines.append("- mean shares CTRL: " + ", ".join(f"{k} {v:.3f}" for k, v in zip(CLASS_KEYS, c.mean(axis=0))))
    lines.append(f"- distance = {_fmt(dist, 4)}, permutation p = {_fmt(p_vec, 4)}")
    lines.append(_plain_statement("Class-share vector", p_vec, len(seeds), PRIMARY_ALPHA))
    lines.append("")

    lines.append("## EXPLORATORY — not pre-registered")
    lines.append("Descriptive only; p-values below are uncorrected and must not be read as confirmatory.")
    lines.append("")
    lines.append("| measure | HET mean (sd) | CTRL mean (sd) | n pairs | mean diff | sign-flip p |")
    lines.append("|---|---|---|---|---|---|")
    for col in list(Z_COLUMNS) + [f"pop_{q}" for q in QUADRANT_LABELS] + ["population"]:
        if col not in summary.columns:
            continue
        s_, hh, cc = paired_arrays(summary, [col])
        if not s_:
            lines.append(f"| {col} | NaN | NaN | 0 | NaN | NaN |")
            continue
        x, y = hh[:, 0], cc[:, 0]
        lines.append(f"| {col} | {x.mean():.3f} ({x.std(ddof=1) if len(x) > 1 else 0:.3f}) | "
                     f"{y.mean():.3f} ({y.std(ddof=1) if len(y) > 1 else 0:.3f}) | {len(s_)} | "
                     f"{(x - y).mean():.3f} | {sign_flip_test(x - y):.4f} |")
    lines.append("")
    lines.append("Quadrants: TL/TR/BL/BR = Pond/Meadow/Mud/Ice in HET and Control_TL..BR in CTRL.")
    lines.append("")

    if series:
        plots = make_plots(series, out_dir)
        lines.append("## Plots")
        lines.extend(f"- {p}" for p in plots)
        lines.append("Class colours are the fixed analytics.CLASSES colours.")
    path = out_dir / "results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _plain_statement(title: str, p: float, n: int, alpha: float = ALPHA) -> str:
    if n == 0 or not np.isfinite(p):
        return f"- Plain statement: {title}: no test possible (no complete pairs)."
    if p < alpha:
        return (f"- Plain statement: {title}: difference between HET and CTRL at alpha {alpha:.4f} "
                f"(p = {p:.4f}, n = {n} seed pairs). One experiment, not yet replicated.")
    return (f"- Plain statement: {title}: NO statistically significant difference between HET and CTRL was found "
            f"at alpha {alpha:.4f} (p = {p:.4f}, n = {n} seed pairs). This is a null result, not proof of no effect.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse BRIEF-001 runs (HET vs CTRL).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="experiment folder written by the runner")
    args = parser.parse_args(argv)
    path = analyse(args.out)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
