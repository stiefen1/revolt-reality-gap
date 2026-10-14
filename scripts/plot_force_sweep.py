"""Plot the expected return of RARL against the adversary force limit used in training.

Reads one or more result folders of scripts/evaluate_runs.py, each evaluated
under one test condition (e.g. nominal, stronger current), and draws each RARL
group's expected return (mean over seeds of each model's mean episode reward)
at its surge force limit, with its 95% bootstrap confidence interval. One line
per test condition. Groups without an adversary (PPO) are left out.

Only the mean is plotted: with ten seeds per force level, IQM (middle five
seeds) and CVaR are too noisy to compare between levels.

Writes <out>.png and <out>.csv (the group statistics with their force).

Usage (each argument is <result folder>=<condition label>):
    python scripts/plot_force_sweep.py results/sweep/nominal=Nominal --out plots/sweep/force_nominal
    python scripts/plot_force_sweep.py results/sweep/nominal=Nominal \
        "results/sweep/current_0.5=Current 0.5 m/s" "results/sweep/wind_15=Wind 15 m/s" \
        --out plots/sweep/force_conditions
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import INK_SECONDARY, apply_style, group_force

CONDITION_COLORS = ["#1c5cab", "#1f9e89", "#c2410c", "#7c3aed", "#52514e"]


def load(results: list[str]) -> pd.DataFrame:
    frames = []
    for item in results:
        folder, sep, label = item.partition("=")
        if not sep:
            sys.exit(f"Expected <result folder>=<condition label>, got {item!r}")
        summary = Path(folder) / "summary_groups.csv"
        if not summary.is_file():
            sys.exit(f"{summary} not found; run scripts/evaluate_runs.py --out {folder} first")
        groups = pd.read_csv(summary)
        groups = groups[groups["group"].str.startswith("RARL")]
        frames.append(groups.assign(condition=label, force=groups["group"].map(group_force)))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", metavar="FOLDER=LABEL",
                        help="Result folder of evaluate_runs.py and its test condition label")
    parser.add_argument("--out", default="plots/force_sweep", help="Output path without extension")
    args = parser.parse_args()

    apply_style()
    groups = load(args.results)
    if groups.empty:
        sys.exit("No RARL groups found in the given result folders")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    groups.sort_values(["condition", "force"]).to_csv(out.with_suffix(".csv"), index=False)

    conditions = list(dict.fromkeys(groups["condition"]))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for i, condition in enumerate(conditions):
        color = CONDITION_COLORS[i % len(CONDITION_COLORS)]
        rows = groups[groups["condition"] == condition].sort_values("force")
        ax.fill_between(rows["force"], rows["mean_ci95_low"], rows["mean_ci95_high"],
                        color=color, alpha=0.15, linewidth=0)
        ax.plot(rows["force"], rows["mean_reward"], color=color, marker="o", markersize=5, label=condition)
    forces = sorted(groups["force"].unique())
    ax.set_xticks(forces, [f"{f:g}" for f in forces])
    ax.set_title("RARL expected return against adversary force limit", loc="left", fontsize=11)
    ax.set_xlabel("Adversary force limit in training, surge/sway (N)")
    ax.set_ylabel("Expected return (mean episode reward)")
    if len(conditions) > 1:
        ax.legend(title="Test condition", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.text(0.01, 0.01, "Line: mean over seeds. Band: 95% bootstrap confidence interval.",
             fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out.with_suffix(".png"))
    print(f"Saved {out.with_suffix('.png')} and {out.with_suffix('.csv')}")
