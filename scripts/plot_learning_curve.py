"""Plot test performance against training iteration (RARL paper, Fig. 2).

One iteration is one RARL round: a protagonist phase and an adversary phase of
--steps-per-iteration protagonist steps each (20,480 in our configs). For PPO, an
iteration is the same number of controller steps, so both methods line up.
Line: mean over seeds of each checkpoint's expected return, tested without any
disturbance. Band: +/- one standard deviation over seeds, as in the paper.

Usage:
    python scripts/plot_learning_curve.py results/long_02/learning_curve --out plots/long_02/learning_curve.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import INK_SECONDARY, apply_style, group_color, order_groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", help="Output folder of evaluate_checkpoints.py")
    parser.add_argument("--steps-per-iteration", type=int, default=20480, help="Protagonist steps per RARL round")
    parser.add_argument("--out", default="plots/learning_curve.png")
    args = parser.parse_args()

    apply_style()
    data = pd.read_csv(Path(args.result_dir) / "checkpoints.csv")
    data["iteration"] = data["step"] / args.steps_per_iteration
    groups = order_groups(data["group"])
    curves = {}
    for group in groups:
        per_iteration = data[data["group"] == group].groupby("iteration")["mean_reward"]
        curves[group] = (per_iteration.mean(), per_iteration.std(), per_iteration.size().max())

    fig, ax = plt.subplots(figsize=(9, 4.4))
    # Bands first so no band covers another group's line.
    for group, (mean, std, _) in curves.items():
        ax.fill_between(mean.index, mean - std, mean + std, color=group_color(group), alpha=0.15, linewidth=0)
    for group, (mean, _, n) in curves.items():
        ax.plot(mean.index, mean, color=group_color(group), label=f"{group} (n={n})")
    ax.set_xlabel("Iteration (one protagonist + one adversary phase)")
    ax.set_ylabel("Expected return, tested without disturbance")
    ax.set_title("Learning curve: test performance during training", loc="left", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.01, 0.01, "Line: mean over seeds. Band: ± one standard deviation over seeds.",
             fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out}")
