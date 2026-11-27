"""One figure per statistic saved in metrics.csv.

Usage:
    python plot_metrics.py <machine> <dir> [--out <plots_dir>]

<machine> identifies where the runs were launched (e.g. g, c, s): it is shown
in every figure as given.
<dir> (absolute or relative) is either a run folder containing metrics.csv or
any parent folder: every metrics.csv found below it becomes one line per figure.

Every column of metrics.csv except "epoch" gets its own figure, saved as
<plots_dir>/<column>.png (default <plots_dir>: <dir>/plots). Each line is
labelled with the seed of the run and the number of epochs done.
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot_experiments import find_runs, load_params

LOG_SCALE = {"flops"}


def run_seed(run_dir, params):
    seed = getattr(params, "seed", None)
    if seed is not None:
        return seed
    # fallback: exp_id of the form seed<N>_<timestamp>
    m = re.match(r"seed(\d+)", run_dir.name)
    return int(m.group(1)) if m else "?"


def load_run(run_dir):
    df = pd.read_csv(run_dir / "metrics.csv")
    if df.empty:
        print(f"warning: {run_dir / 'metrics.csv'} is empty, skipped")
        return None
    df = df.sort_values("epoch").reset_index(drop=True)
    params = load_params(run_dir)
    epochs = int(df["epoch"].max())
    max_epochs = getattr(params, "max_epochs", None)
    return {
        "dir": run_dir,
        "df": df,
        "seed": run_seed(run_dir, params),
        "epochs": epochs,
        "epochs_str": f"{epochs}/{max_epochs} epochs" if max_epochs else f"{epochs} epochs",
        "exp_name": getattr(params, "exp_name", None) or run_dir.parent.name,
    }


def make_labels(runs):
    seeds = [r["seed"] for r in runs]
    for r in runs:
        label = f"seed {r['seed']} · {r['epochs_str']}"
        if seeds.count(r["seed"]) > 1:
            # several runs with the same seed: tell them apart by folder name
            label += f" · {r['dir'].name}"
        r["label"] = label


def plot_column(column, runs, machine, out_dir, colors):
    fig, ax = plt.subplots(figsize=(10, 6))
    for run, color in zip(runs, colors):
        df = run["df"]
        if column not in df.columns or df[column].isna().all():
            continue
        ax.plot(df["epoch"], df[column], marker="o", markersize=3, color=color, label=run["label"])

    exp_names = sorted({r["exp_name"] for r in runs})
    ax.set_title(f"{column} per epoch — {', '.join(exp_names)}")
    fig.suptitle(f"machine: {machine} · {len(runs)} run(s)", fontsize=10, color="dimgray")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(column)
    if column in LOG_SCALE:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()

    path = out_dir / f"{column}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Plot every statistic of metrics.csv, one figure per statistic.")
    parser.add_argument("machine", help="machine the runs were launched on (e.g. g, c, s)")
    parser.add_argument("dir", help="run folder or parent folder containing metrics.csv")
    parser.add_argument("--out", default=None, help="output folder (default: <dir>/plots)")
    args = parser.parse_args()

    root = Path(args.dir).resolve()
    if not root.is_dir():
        raise SystemExit(f"not a folder: {root}")
    runs = [r for r in (load_run(d) for d in find_runs([root])) if r is not None]
    if not runs:
        raise SystemExit(f"no metrics.csv found in {root}")
    make_labels(runs)
    for r in runs:
        print(f"{r['label']}  ({r['dir']})")

    columns = []
    for r in runs:
        for c in r["df"].columns:
            if c != "epoch" and c not in columns and not r["df"][c].isna().all():
                columns.append(c)

    out_dir = Path(args.out).resolve() if args.out else root / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("tab10").colors * (len(runs) // 10 + 1)
    for column in columns:
        plot_column(column, runs, args.machine, out_dir, colors)


if __name__ == "__main__":
    main()
