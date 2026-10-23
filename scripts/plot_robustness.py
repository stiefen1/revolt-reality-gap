"""Plot performance against test-condition strength, one line per group.

Combines several result folders of scripts/evaluate_runs.py, each evaluated
under a different condition (e.g. stronger current), into one figure with
four panels: mean episode reward, IQM over seeds, CVaR 20% and CVaR 10%, each
with its 95% bootstrap confidence band. This is the robustness comparison of the RARL
paper (reward against changed test conditions).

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

from plot_style import INK_SECONDARY, apply_style, group_color, order_groups

PANELS = [("mean_reward", "mean", "Mean episode reward"),
          ("iqm_reward", "iqm", "IQM over seeds (middle 50% of seeds)"),
          ("cvar20", "cvar20", "CVaR 20%: mean of the worst 20% of episodes"),
          ("cvar10", "cvar10", "CVaR 10%: mean of the worst 10% of episodes")]


def load(results: list[str]) -> pd.DataFrame:
    frames = []
    for item in results:
        folder, sep, value = item.rpartition("=")
        if not sep:
            sys.exit(f"Expected <result folder>=<condition value>, got {item!r}")
        summary = Path(folder) / "summary_groups.csv"
        if not summary.is_file():
            sys.exit(f"{summary} not found; run scripts/evaluate_runs.py --out {folder} first")
        frames.append(pd.read_csv(summary).assign(condition=float(value), result_dir=folder))
    return pd.concat(frames, ignore_index=True).sort_values("condition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", metavar="FOLDER=VALUE",
                        help="Result folder of evaluate_runs.py and its condition value")
    parser.add_argument("--xlabel", default="Test condition")
    parser.add_argument("--out", default="plots/robustness", help="Output path without extension")
    args = parser.parse_args()

    apply_style()
    data = load(args.results)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out.with_suffix(".csv"), index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    for ax, (column, stat, title) in zip(axes.flat, PANELS):
        for group in order_groups(data["group"]):
            rows = data[data["group"] == group]
            color = group_color(group)
            ax.fill_between(rows["condition"], rows[f"{stat}_ci95_low"], rows[f"{stat}_ci95_high"],
                            color=color, alpha=0.18, linewidth=0)
            ax.plot(rows["condition"], rows[column], color=color, marker="o", markersize=5, label=group)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(args.xlabel)
        ax.set_ylabel("Episode reward (sum over steps)")
        ax.set_xticks(sorted(data["condition"].unique()))
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.text(0.01, 0.01, "Line: group statistic over seeds. Band: 95% bootstrap confidence interval.",
             fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out.with_suffix(".png"))
    print(f"Saved {out.with_suffix('.png')} and {out.with_suffix('.csv')}")
