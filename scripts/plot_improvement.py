"""Plot each RARL group's improvement over PPO against test-condition strength.

The relative version of scripts/plot_robustness.py: the same result folders (one
per condition strength, each with the PPO models) and the same four panels, but
each panel shows

    improvement = 100 * (RARL statistic - PPO statistic) / PPO statistic   (%)

for the mean episode reward, IQM over seeds, CVaR 20% and CVaR 10%, one line per
RARL group, with its 95% bootstrap confidence band (PPO and RARL seeds resampled
independently). A band entirely above 0 means RARL is clearly better than PPO;
a band that contains 0 means no clear difference.

Writes <out>.png and <out>.csv (every improvement with its CI).

Usage (each argument is <result folder>=<condition value>):
    python scripts/plot_improvement.py \
        results/long_02/damping_0.5=0.5 results/long_02/nominal=1 results/long_02/damping_1.5=1.5 \
        --xlabel "Damping scale" --out plots/long_02/improvement_vs_damping
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_runs import iqm
from plot_force_sweep import improvement_ci
from plot_style import INK_SECONDARY, apply_style, group_color, order_groups

# (per-model column of summary_models.csv, statistic over seeds, panel title)
PANELS = [("mean_reward", np.mean, "Mean episode reward"),
          ("mean_reward", iqm, "IQM over seeds (middle 50% of seeds)"),
          ("cvar20", np.mean, "CVaR 20%: mean of the worst 20% of episodes"),
          ("cvar10", np.mean, "CVaR 10%: mean of the worst 10% of episodes")]


def load(results: list[str]) -> pd.DataFrame:
    """Improvement over PPO of every RARL group, panel and condition."""
    rows = []
    for item in results:
        folder, sep, value = item.rpartition("=")
        if not sep:
            sys.exit(f"Expected <result folder>=<condition value>, got {item!r}")
        summary = Path(folder) / "summary_models.csv"
        if not summary.is_file():
            sys.exit(f"{summary} not found; run scripts/evaluate_runs.py --out {folder} first")
        models = pd.read_csv(summary)
        if "PPO" not in set(models["group"]):
            sys.exit(f"No PPO group in {summary}; evaluate the PPO models together with RARL")
        ppo = models[models["group"] == "PPO"]
        for group in order_groups(models["group"]):
            if not group.startswith("RARL"):
                continue
            rarl = models[models["group"] == group]
            for column, statistic, title in PANELS:
                r, p = rarl[column].to_numpy(), ppo[column].to_numpy()
                low, high = improvement_ci(r, p, statistic=statistic)
                rows.append({"condition": float(value), "group": group, "panel": title,
                             "improvement": 100 * (statistic(r) - statistic(p)) / statistic(p),
                             "ci95_low": low, "ci95_high": high, "result_dir": folder})
    return pd.DataFrame(rows).sort_values("condition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", metavar="FOLDER=VALUE",
                        help="Result folder of evaluate_runs.py and its condition value")
    parser.add_argument("--xlabel", default="Test condition")
    parser.add_argument("--out", default="plots/improvement", help="Output path without extension")
    args = parser.parse_args()

    apply_style()
    data = load(args.results)
    if data.empty:
        sys.exit("No RARL groups found in the given result folders")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out.with_suffix(".csv"), index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    for ax, (_, _, title) in zip(axes.flat, PANELS):
        ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
        for group in order_groups(data["group"]):
            rows = data[(data["group"] == group) & (data["panel"] == title)]
            color = group_color(group)
            ax.fill_between(rows["condition"], rows["ci95_low"], rows["ci95_high"],
                            color=color, alpha=0.18, linewidth=0)
            ax.plot(rows["condition"], rows["improvement"], color=color, marker="o", markersize=5, label=group)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(args.xlabel)
        ax.set_ylabel("Improvement over PPO (%)")
        ax.set_xticks(sorted(data["condition"].unique()))
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.text(0.01, 0.01, "Line: RARL improvement over PPO. Band: 95% bootstrap confidence interval. "
             "Above 0: RARL better.", fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out.with_suffix(".png"))
    print(f"Saved {out.with_suffix('.png')} and {out.with_suffix('.csv')}")
