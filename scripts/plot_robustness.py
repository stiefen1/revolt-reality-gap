"""Plot performance against test-condition strength, one line per group.

Combines several result folders of scripts/evaluate_runs.py, each evaluated
under a different condition (e.g. stronger current), into one figure with
three panels: expected return, CVaR 20% and CVaR 10%, each with its 95%
bootstrap confidence band.

Writes <out>.png and <out>.csv (the combined group summaries).

Usage (each argument is <result folder>=<condition value>):
    python scripts/plot_robustness.py \
        results/nominal=0.1 results/current_0.3=0.3 results/current_0.5=0.5 \
        --xlabel "Maximum current speed (m/s)" --out plots/robustness_current
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import order_groups

parser = argparse.ArgumentParser()
parser.add_argument("results", nargs="+", metavar="FOLDER=VALUE")
parser.add_argument("--xlabel", default="Test condition")
parser.add_argument("--out", default="plots/robustness", help="Output path without extension")
args = parser.parse_args()

frames = []
for item in args.results:
    folder, value = item.rsplit("=", 1)
    frames.append(pd.read_csv(Path(folder) / "summary_groups.csv").assign(condition=float(value)))
data = pd.concat(frames).sort_values("condition")
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
data.to_csv(out.with_suffix(".csv"), index=False)

# (column, CI prefix, title)
panels = [("mean_reward", "mean", "Expected return"),
          ("cvar20", "cvar20", "CVaR 20% (worst 20% of episodes)"),
          ("cvar10", "cvar10", "CVaR 10% (worst 10% of episodes)")]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (column, ci, title) in zip(axes, panels):
    for group in order_groups(data["group"]):
        rows = data[data["group"] == group]
        ax.plot(rows["condition"], rows[column], marker="o", label=group)
        ax.fill_between(rows["condition"], rows[f"{ci}_ci95_low"], rows[f"{ci}_ci95_high"], alpha=0.2)
    ax.set_title(title)
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel("Episode reward")
axes[0].legend()
fig.tight_layout()
fig.savefig(out.with_suffix(".png"), dpi=150)
print(f"Saved {out.with_suffix('.png')} and {out.with_suffix('.csv')}")
