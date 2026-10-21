"""Percentile plot of the trained policies (RARL paper, Figs. 3 and 4).

Each seed's expected return is sorted from worst to best within its method and
plotted against its percentile: 0 = worst seed, 100 = best seed. A line that is
higher on the left means the method's unlucky seeds still give good policies.

Without disturbance (Fig. 3): use the nominal result folder.
With a learned adversarial disturbance (Fig. 4): use the attack result folder.

Usage:
    python scripts/plot_percentile.py results/long_02/nominal --title "Without disturbance" \
        --out plots/long_02/percentile_nominal.png
    python scripts/plot_percentile.py results/long_02/attack --title "With learned adversarial disturbance" \
        --out plots/long_02/percentile_attack.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import INK_SECONDARY, apply_style, group_color, order_groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", help="Output folder of evaluate_runs.py")
    parser.add_argument("--title", default="")
    parser.add_argument("--out", default="plots/percentile.png")
    args = parser.parse_args()

    apply_style()
    models = pd.read_csv(Path(args.result_dir) / "summary_models.csv")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for group in order_groups(models["group"]):
        rewards = np.sort(models.loc[models["group"] == group, "mean_reward"].to_numpy())
        percentile = np.linspace(0, 100, len(rewards))  # Worst seed at 0, best at 100.
        ax.plot(percentile, rewards, color=group_color(group), marker="o", markersize=3,
                label=f"{group} (n={len(rewards)})")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentile of trained policies (seeds), worst to best")
    ax.set_ylabel("Expected return (mean episode reward)")
    ax.set_title(f"Percentile plot: {args.title}" if args.title else "Percentile plot", loc="left", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.01, 0.01, "Each dot: one trained model (seed), from its test episodes.",
             fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out}")
