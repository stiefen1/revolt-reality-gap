"""Episode returns of every setting in a force-limit grid, as violins, one panel per test.

One violin per group (PPO, then the RARL settings sorted by surge, sway and yaw limit), holding
every episode of every seed. Dots mark the mean, triangles the CVaR 10% (mean over seeds of each
seed's CVaR, as in summary_groups.csv). Dashed and dotted lines are PPO's mean and CVaR 10%.

    python scripts/plot_grid_distribution.py results/grid20 --out plots/grid20/grid_distribution.png \
        --highlight "RARL 10/10/0" "RARL 20/10/10"
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

# Test folder and panel title, top to bottom. The DR-combined test chose the settings, so it comes first.
TESTS = [("domain_random", "DR-combined test"), ("nominal", "Calm test")]


def cvar10(returns: np.ndarray) -> float:
    returns = np.sort(returns)
    return returns[: max(1, len(returns) // 10)].mean()


def limits(group: str) -> tuple[float, ...]:
    return tuple(float(x) for x in group.split()[1].split("/"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="experiment results folder, e.g. results/grid20")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--highlight", nargs="*", default=[], help="groups to shade")
    args = parser.parse_args()

    ps.apply_style()
    # Drawn at the printed width (about \textwidth), so the fonts are not scaled down in the report.
    plt.rcParams.update({"font.size": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 8})
    tests = [(t, title) for t, title in TESTS if (args.results / t / "episodes.csv").exists()]
    fig, axes = plt.subplots(len(tests), 1, figsize=(6.3, 2.9 * len(tests)), sharex=True, squeeze=False)
    for ax, (test, title) in zip(axes[:, 0], tests):
        df = pd.read_csv(args.results / test / "episodes.csv", usecols=["episode_reward", "group", "run"])
        df["group"] = df["group"].replace({"RARL 0 N": "RARL 0/0/0"})
        rarl = sorted((g for g in df.group.unique() if g != "PPO"), key=limits)
        groups = ["PPO"] + rarl
        x = np.arange(len(groups))
        by_group = [df[df.group == g] for g in groups]

        violins = ax.violinplot([d.episode_reward.values for d in by_group], positions=x, widths=0.85,
                                showextrema=False)
        for body, g in zip(violins["bodies"], groups):
            body.set_facecolor(ps.PPO_COLOR if g == "PPO" else ps.RARL_RAMP[2])
            body.set_alpha(0.45)
            body.set_edgecolor("none")
        means = [d.episode_reward.mean() for d in by_group]
        cvars = [d.groupby("run").episode_reward.apply(lambda r: cvar10(r.values)).mean() for d in by_group]
        ax.scatter(x, means, s=8, color=ps.INK, zorder=3, label="Mean")
        ax.scatter(x, cvars, s=10, marker="v", color=ps.INK_SECONDARY, zorder=3, label="CVaR$_{10}$")
        ax.axhline(means[0], color=ps.PPO_COLOR, lw=1, ls="--", zorder=1, label="PPO mean")
        ax.axhline(cvars[0], color=ps.PPO_COLOR, lw=1, ls=":", zorder=1, label="PPO CVaR$_{10}$")

        # Separators between PPO and each block of equal surge limit.
        surges = [limits(g)[0] for g in rarl]
        ax.axvline(0.5, color=ps.AXIS, lw=0.8)
        for i in range(1, len(rarl)):
            if surges[i] != surges[i - 1]:
                ax.axvline(i + 0.5, color=ps.AXIS, lw=0.8)
        for xi, g in zip(x, groups):
            if g in args.highlight:
                ax.axvspan(xi - 0.5, xi + 0.5, color=ps.GRID, alpha=0.7, zorder=0)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Episode return")
        ax.set_ylim(bottom=0)

    axes[0, 0].legend(loc="lower left", ncol=4, bbox_to_anchor=(0, 1.1))
    ax = axes[-1, 0]
    ax.set_xticks(x)
    ax.set_xticklabels(["PPO"] + [ps.display_label(g).split(" ", 1)[1] for g in rarl], rotation=90)
    ax.set_xlabel("Adversary force limits [surge N, sway N, yaw N·m]")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
