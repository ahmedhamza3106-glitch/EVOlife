"""brief002_pilot_summary.py - summarise the BRIEF-002 Step A pilot (descriptive only, no tests).

Reads every ``<RUN>_seedNN/`` folder written by brief002_runner.py and reports, per run and per
condition, over the LAST 20% of each run (the BRIEF-002 primary window):
  * single_segment_share  (primary outcome of Step B; here only descriptive)
  * mean_path_length      (mean path length of living creatures, px)
  * mean_net_displacement (mean straight-line distance from birth place of living creatures, px)
  * mean_limb_count, population, extinction time

With only 3 seeds this is a pilot to choose parameters, NOT a result. No p-values are computed.

Usage:
  venv\\Scripts\\python.exe tools\\brief002_pilot_summary.py --root data\\experiments\\BRIEF-002-pilot --out results\\BRIEF-002-pilot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

LAST_FRACTION: float = 0.2      # final window used by BRIEF-002 (last 20% of the run)
MEASURES = ("single_segment_share", "mean_path_length", "mean_net_displacement", "mean_limb_count", "population")


def load_runs(root: Path) -> List[dict]:
    """One dict per complete run: label, seed, metadata, timeseries."""
    runs = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir() and "_seed" in p.name):
        meta_path = run_dir / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ts = pd.read_csv(run_dir / "timeseries.csv")
        runs.append({"label": meta["condition"], "seed": int(meta["seed"]), "meta": meta, "ts": ts})
    if not runs:
        raise RuntimeError(f"no complete runs found under {root}")
    return runs


def summarise(runs: Sequence[dict]) -> pd.DataFrame:
    rows = []
    for run in runs:
        ts = run["ts"]
        snaps = ts[ts["row_kind"] == "snapshot"]
        duration = float(run["meta"]["duration"])
        window = snaps[snaps["time"] >= (1.0 - LAST_FRACTION) * duration]
        row = {"run": run["label"], "seed": run["seed"],
               "extinct_at": run["meta"]["extinct_at"], "births": run["meta"]["counters"]["births"],
               "food_items": run["meta"]["food_item_total"]}
        for m in MEASURES:
            row[m] = float(window[m].mean()) if (not window.empty and m in window) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["run", "seed"]).reset_index(drop=True)


def plot_over_time(runs: Sequence[dict], measure: str, path: Path, ylabel: str) -> None:
    labels = sorted({r["label"] for r in runs}, key=lambda s: (s != "BASE", s))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    for k, label in enumerate(labels):
        for run in (r for r in runs if r["label"] == label):
            snaps = run["ts"][run["ts"]["row_kind"] == "snapshot"]
            ax.plot(snaps["time"], snaps[measure], color=colours[k % len(colours)], lw=1.2, alpha=0.8,
                    label=label if run["seed"] == min(r["seed"] for r in runs if r["label"] == label) else None)
    ax.set_xlabel("simulated time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} - pilot, one line per seed")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="BRIEF-002 pilot summary (descriptive)")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = load_runs(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    table = summarise(runs)
    table.to_csv(args.out / "pilot_runs.csv", index=False, lineterminator="\n")
    means = table.groupby("run")[list(MEASURES)].mean()
    means["extinctions"] = table.groupby("run")["extinct_at"].apply(lambda s: int(s.notna().sum()))
    means["n_seeds"] = table.groupby("run")["seed"].count()
    means.to_csv(args.out / "pilot_means.csv", lineterminator="\n")
    plot_over_time(runs, "single_segment_share", args.out / "single_segment_share.png", "single-segment share")
    plot_over_time(runs, "mean_path_length", args.out / "mean_path_length.png", "mean path length (px)")
    plot_over_time(runs, "population", args.out / "population.png", "population")
    pd.set_option("display.width", 160)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print(means.to_string(float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
