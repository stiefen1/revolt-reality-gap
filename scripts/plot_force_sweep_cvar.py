"""Plot RARL's worst-case improvement over PPO (CVaR 10% and 20%) against the adversary limit.

CVaR x%: each model's mean reward over its worst x% of test episodes, averaged
over the seeds of a group. Improvement: 100 * (RARL CVaR - PPO CVaR) / PPO CVaR (%).
Band: 95% bootstrap confidence interval. The result folder must contain the PPO models.

Usage:
    python scripts/plot_force_sweep_cvar.py results/sweep/nominal --out plots/sweep/force_cvar.png
    python scripts/plot_force_sweep_cvar.py results/yaw_sweep/nominal --axis yaw --out plots/yaw_sweep/cvar.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_force_sweep import AXES, improvements
from plot_style import INK_SECONDARY, apply_style

# (column in summary_groups.csv, label, colour)
STATS = [("cvar20", "CVaR 20% (worst 20% of episodes)", "#1c5cab"),
         ("cvar10", "CVaR 10% (worst 10% of episodes)", "#c2410c")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", help="Output folder of evaluate_runs.py")
    parser.add_argument("--axis", choices=list(AXES), default="surge",
                        help="Limit on the x-axis: surge (force sweep), yaw (yaw sweep) or prob (adversary probability)")
    parser.add_argument("--out", default="plots/force_sweep_cvar.png")
    args = parser.parse_args()

    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    for column, label, color in STATS:
        rarl = improvements(Path(args.result_dir), column, args.axis)
        ax.fill_between(rarl["force"], rarl["ci95_low"], rarl["ci95_high"], color=color, alpha=0.15, linewidth=0)
        ax.plot(rarl["force"], rarl["improvement"], color=color, marker="o", markersize=5, label=label)
    ax.set_xticks(rarl["force"], [f"{f:g}" for f in rarl["force"]])
    ax.set_title("RARL worst-case improvement over PPO against " + (
        "adversary probability" if args.axis == "prob" else f"adversary {args.axis} limit"), loc="left", fontsize=11)
    # "RARL 10 N" groups have equal surge and sway limits; "RARL 10/5/0" groups name each limit.
    equal_surge_sway = args.axis == "surge" and not rarl["group"].str.contains("/").any()
    if args.axis == "prob":
        ax.set_xlabel("Probability that the adversary acts in a training episode")
    else:
        ax.set_xlabel("Adversary force limit in training, surge/sway (N)" if equal_surge_sway
                      else f"Adversary limit in training, {AXES[args.axis][1]}")
    ax.set_ylabel("CVaR improvement over PPO (%)")
    ax.legend(loc="lower left")
    fig.text(0.01, 0.01, "Line: improvement of the seed means. Band: 95% bootstrap confidence interval.",
             fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out}")
