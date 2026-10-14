"""Plot the output of scripts/evaluate_runs.py as PNG files.

    <out>/reward_by_group.png        expected return, IQM, CVaR 10% and CVaR 20% per group, with 95% CI
    <out>/reward_distribution.png    all episode rewards per group (box plot)
    <out>/step_reward_mean.png       mean reward per step for every group (needs <result_dir>/steps)

Usage:
    python scripts/plot_eval.py results/nominal --out plots/nominal
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import order_groups

parser = argparse.ArgumentParser()
parser.add_argument("result_dir", help="Output folder of evaluate_runs.py")
parser.add_argument("--out", help="Where to save PNGs (default: <result_dir>/plots)")
args = parser.parse_args()

result_dir = Path(args.result_dir)
out = Path(args.out) if args.out else result_dir / "plots"
out.mkdir(parents=True, exist_ok=True)
episodes = pd.read_csv(result_dir / "episodes.csv")
groups = pd.read_csv(result_dir / "summary_groups.csv")
order = order_groups(groups["group"])
groups = groups.set_index("group").loc[order]

# Group statistics with their 95% bootstrap CI: (column, CI prefix, title)
panels = [("mean_reward", "mean", "Expected return (mean over seeds)"),
          ("iqm_reward", "iqm", "IQM over seeds"),
          ("cvar10", "cvar10", "CVaR 10% (worst 10% of episodes)"),
          ("cvar20", "cvar20", "CVaR 20% (worst 20% of episodes)")]
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, (column, ci, title) in zip(axes.flat, panels):
    center = groups[column]
    error = [center - groups[f"{ci}_ci95_low"], groups[f"{ci}_ci95_high"] - center]
    ax.errorbar(order, center, yerr=error, fmt="o", capsize=4)
    ax.set_title(title)
    ax.set_ylabel("Episode reward")
fig.tight_layout()
fig.savefig(out / "reward_by_group.png", dpi=150)
plt.close(fig)

# Every test episode, pooled over seeds.
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.boxplot([episodes.loc[episodes["group"] == g, "episode_reward"] for g in order], tick_labels=order)
ax.set_title("All test episodes, pooled over seeds")
ax.set_ylabel("Episode reward")
fig.tight_layout()
fig.savefig(out / "reward_distribution.png", dpi=150)
plt.close(fig)

# Mean reward per step; skipped when the per-step files were not copied.
if (result_dir / "steps").is_dir():
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for group in order:
        runs = episodes.loc[episodes["group"] == group, "run"].unique()
        steps = pd.concat(pd.read_csv(result_dir / "steps" / f"{run}.csv") for run in runs)
        ax.plot(steps.groupby("step")["reward"].mean(), label=group)
    ax.set_title("Mean reward per step over all test episodes")
    ax.set_xlabel("Step")
    ax.set_ylabel("Reward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "step_reward_mean.png", dpi=150)
    plt.close(fig)

print(f"Plots saved to {out}")
