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

from plot_style import INK_SECONDARY, SURFACE, apply_style, display_label, group_color, order_groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("nominal_dir", help="evaluate_runs.py folder without adversary")
    parser.add_argument("attack_dir", help="evaluate_runs.py folder with the second condition")
    parser.add_argument("--title", default="", help="figure title (default: none)")
    parser.add_argument("--labels", nargs=2, default=["No adversary", "Fresh adversary"],
                        metavar=("BEFORE", "AFTER"))
    parser.add_argument("--out", default="plots/attack.png")
    parser.add_argument("--half-width", action="store_true",
                        help="draw at print size for a panel half the text width (report Fig. 6)")
    args = parser.parse_args()

    apply_style()
    nominal = pd.read_csv(Path(args.nominal_dir) / "summary_groups.csv").set_index("group")
    attack = pd.read_csv(Path(args.attack_dir) / "summary_groups.csv").set_index("group")
    order = order_groups(attack.index)
    x = np.arange(len(order))

    # --half-width draws at print size (half the text width), so the fonts print at 9-10 pt.
    small = args.half_width
    ms, mew, small_font = (5, 1.2, 9) if small else (7, 1.5, 10)
    fig, ax = plt.subplots(figsize=(3.1, 2.5) if small else (7.5, 4.4))
    for i, group in enumerate(order):
        color = group_color(group)
        before, after = nominal.loc[group], attack.loc[group]
        ax.plot([i - 0.12, i + 0.12], [before["mean_reward"], after["mean_reward"]], color=color,
                linewidth=1, alpha=0.6, zorder=1)
        # Open marker: first condition (args.labels[0]). Filled marker: second (args.labels[1]).
        for shift, row, face in [(-0.12, before, SURFACE), (0.12, after, color)]:
            center = row["mean_reward"]
            ax.errorbar(i + shift, center, yerr=[[center - row["mean_ci95_low"]], [row["mean_ci95_high"] - center]],
                        fmt="o", ms=ms, color=color, mfc=face, mew=mew, ecolor=INK_SECONDARY,
                        elinewidth=1 if small else 1.2, capsize=2 if small else 3, zorder=2)
        drop = (after["mean_reward"] / before["mean_reward"] - 1) * 100
        print(f"{group}: {before['mean_reward']:.0f} -> {after['mean_reward']:.0f} ({drop:+.1f}%)")
        ax.annotate(f"{drop:+.0f}%", (i + 0.12, after["mean_reward"]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=small_font, color=color, fontweight="bold")

    ax.set_xticks(x, [display_label(g) for g in order])
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylabel("Mean return")
    if args.title:
        ax.set_title(args.title, loc="left", fontsize=11)
    handles = [Line2D([], [], marker="o", ms=ms, ls="", color=INK_SECONDARY, mfc=SURFACE, mew=mew, label=args.labels[0]),
               Line2D([], [], marker="o", ms=ms, ls="", color=INK_SECONDARY, label=args.labels[1])]
    if small:
        # Inside the axes: the upper right is empty because RARL's nominal return is below PPO's.
        ax.legend(handles=handles, loc="upper right", fontsize=small_font, handletextpad=0.2, borderaxespad=0.2)
    else:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out}")
