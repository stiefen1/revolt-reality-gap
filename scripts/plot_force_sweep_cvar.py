"""Plot RARL's worst-case improvement over PPO (CVaR 10% and 20%) against the adversary force limit.

CVaR x%: each model's mean reward over its worst x% of test episodes, averaged
over the seeds of a group. Improvement: 100 * (RARL CVaR - PPO CVaR) / PPO CVaR (%).
The result folder must contain the PPO models.

Usage:
    python scripts/plot_force_sweep_cvar.py results/sweep/nominal --out plots/sweep/force_cvar.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_force_sweep import improvements
from plot_style import INK_SECONDARY, apply_style

# (column in summary_groups.csv, label, colour)
STATS = [("cvar20", "CVaR 20% (worst 20% of episodes)", "#1c5cab"),
         ("cvar10", "CVaR 10% (worst 10% of episodes)", "#c2410c")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", help="Output folder of evaluate_runs.py")
    parser.add_argument("--out", default="plots/force_sweep_cvar.png")
    args = parser.parse_args()

    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    for column, label, color in STATS:
        rarl = improvements(Path(args.result_dir), column)
        ax.plot(rarl["force"], rarl["improvement"], color=color, marker="o", markersize=5, label=label)
    ax.set_xticks(rarl["force"], [f"{f:g}" for f in rarl["force"]])
    ax.set_title("RARL worst-case improvement over PPO against adversary force limit", loc="left", fontsize=11)
    ax.set_xlabel("Adversary force limit in training, surge/sway (N)")
    ax.set_ylabel("CVaR improvement over PPO (%)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out}")
