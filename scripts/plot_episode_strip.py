"""Episode returns per test and group as jittered dots (one dot per episode), as in Monnet et al. (2026), Fig. 14.

Each test is one position on the x-axis, each group one colour. There are too many episodes to show
them all, so the dots are a fixed number of random episodes per seed (the same episode seeds for
every model). Bars mark the mean and triangles the CVaR 10% (mean over seeds of each seed's CVaR),
both over all episodes, so they match summary_groups.csv.

    python scripts/plot_episode_strip.py results/confirm/nominal=Calm \
        results/confirm/domain_random_env=DR-env results/confirm/domain_random_vessel=DR-vessel \
        results/confirm/domain_random=DR-combined --out plots/confirm/episode_strip.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

MARKERS = ["o", "s", "D", "^", "P"]


def cvar10(returns: np.ndarray) -> float:
    returns = np.sort(returns)
    return returns[: max(1, len(returns) // 10)].mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tests", nargs="+", help="<result folder>=<label>")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-seed", type=int, default=6, help="episodes shown per seed")
    args = parser.parse_args()

    ps.apply_style()
    rng = np.random.default_rng(0)
    tests = [t.split("=", 1) for t in args.tests]
    data = [pd.read_csv(Path(folder) / "episodes.csv", usecols=["episode", "episode_reward", "group", "run"])
            for folder, _ in tests]
    groups = ps.order_groups(data[0].group.unique())
    width = 0.8 / len(groups)
    shown = rng.choice(np.sort(data[0].episode.unique()), size=args.per_seed, replace=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, df in enumerate(data):
        for k, g in enumerate(groups):
            d = df[df.group == g]
            center = i + (k - (len(groups) - 1) / 2) * width
            dots = d[d.episode.isin(shown)]
            ax.scatter(center + rng.uniform(-0.35, 0.35, len(dots)) * width, dots.episode_reward,
                       s=7, alpha=0.5, lw=0, color=ps.group_color(g), marker=MARKERS[k % len(MARKERS)],
                       label=ps.display_label(g) if i == 0 else None)
            mean = d.episode_reward.mean()
            cvar = d.groupby("run").episode_reward.apply(lambda r: cvar10(r.values)).mean()
            ax.hlines(mean, center - 0.4 * width, center + 0.4 * width, color=ps.INK, lw=2, zorder=3)
            ax.scatter(center, cvar, marker="v", s=30, color=ps.INK, zorder=3)

    ax.set_xticks(range(len(tests)))
    ax.set_xticklabels([label for _, label in tests])
    ax.set_ylabel("Episode return")
    ax.set_ylim(bottom=0)
    handles, labels = ax.get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=ps.INK, lw=2), plt.Line2D([], [], marker="v", ls="", color=ps.INK)]
    labels += ["Mean", "CVaR$_{10}$"]
    ax.legend(handles, labels, loc="upper right", markerscale=2, fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
