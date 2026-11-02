"""Plot a before/after test: each group's expected return in two conditions.

Every model is tested once without disturbance (nominal) and once in a second
condition on the same episodes (e.g. a fresh adversary from
scripts/train_attackers.py, or test-time domain randomization). The drop shows
how robust each method is (RARL paper, Fig. 4, for the attack test).

Usage:
    python scripts/plot_attack.py results/long_02/nominal results/long_02/attack --out plots/long_02/attack.png
    python scripts/plot_attack.py results/surge_sweep/nominal results/surge_sweep/domain_random \\
        --title "Domain randomization test" --labels Nominal Randomized --out plots/surge_sweep/domain_random/nominal_vs_domain_random.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import INK_SECONDARY, SURFACE, apply_style, group_color, order_groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("nominal_dir", help="evaluate_runs.py folder without adversary")
    parser.add_argument("attack_dir", help="evaluate_runs.py folder with the second condition")
    parser.add_argument("--title", default="Attack test: expected return without and with a fresh adversary")
    parser.add_argument("--labels", nargs=2, default=["No adversary", "Fresh adversary"],
                        metavar=("BEFORE", "AFTER"))
    parser.add_argument("--out", default="plots/attack.png")
    args = parser.parse_args()

    apply_style()
    nominal = pd.read_csv(Path(args.nominal_dir) / "summary_groups.csv").set_index("group")
    attack = pd.read_csv(Path(args.attack_dir) / "summary_groups.csv").set_index("group")
    order = order_groups(attack.index)
    x = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for i, group in enumerate(order):
        color = group_color(group)
        before, after = nominal.loc[group], attack.loc[group]
        ax.plot([i - 0.12, i + 0.12], [before["mean_reward"], after["mean_reward"]], color=color,
                linewidth=1, alpha=0.6, zorder=1)
        # Open marker: first condition (args.labels[0]). Filled marker: second (args.labels[1]).
        for shift, row, face in [(-0.12, before, SURFACE), (0.12, after, color)]:
            center = row["mean_reward"]
            ax.errorbar(i + shift, center, yerr=[[center - row["mean_ci95_low"]], [row["mean_ci95_high"] - center]],
                        fmt="o", ms=7, color=color, mfc=face, mew=1.5, ecolor=INK_SECONDARY, elinewidth=1.2,
                        capsize=3, zorder=2)
        drop = (after["mean_reward"] / before["mean_reward"] - 1) * 100
        print(f"{group}: {before['mean_reward']:.0f} -> {after['mean_reward']:.0f} ({drop:+.1f}%)")
        ax.annotate(f"{drop:+.0f}%", (i + 0.12, after["mean_reward"]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=10, color=color, fontweight="bold")

    ax.set_xticks(x, order)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylabel("Expected return (mean episode reward)")
    ax.set_title(args.title, loc="left", fontsize=11)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK_SECONDARY, mfc=SURFACE, mew=1.5, label=args.labels[0]),
                       Line2D([], [], marker="o", ls="", color=INK_SECONDARY, label=args.labels[1])],
              loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.01, 0.01, f"Marker: mean over seeds. Bar: 95% bootstrap CI. Label: change from {args.labels[0].lower()}.",
             fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out}")
