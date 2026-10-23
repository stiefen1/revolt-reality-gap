"""Plot the output of scripts/evaluate_runs.py as PNG files.

    <out>/reward_by_group.png        mean, IQM, CVaR 10% and CVaR 20% per group, with 95% CI
    <out>/reward_distribution.png    all episode rewards per group (box plot)
    <out>/step_reward_mean.png       mean reward per step for every group
    <out>/step_reward_<group>.png    reward per step of every episode, and mean +/- 2 std

The step plots need <result_dir>/steps and are skipped when it was not copied.

Usage:
    python scripts/plot_eval.py results/nominal
    python scripts/plot_eval.py results/nominal --out plots/nominal
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import INK, INK_SECONDARY, apply_style, group_color, order_groups


def slug(group: str) -> str:
    return group.lower().replace(" ", "_").replace(".", "p").replace("/", "_")


def plot_reward_by_group(models: pd.DataFrame, groups: pd.DataFrame, order: list[str], path: Path) -> None:
    """Each seed's model is a dot; the marker and bar are the group statistic and its 95% CI."""
    rng = np.random.default_rng(0)
    # (per-seed dots, group statistic, title)
    panels = [("mean_reward", "mean", "Mean episode reward"),
              ("mean_reward", "iqm", "IQM over seeds (middle 50% of seeds)"),
              ("cvar10", "cvar10", "CVaR 10%: mean of the worst 10% of episodes"),
              ("cvar20", "cvar20", "CVaR 20%: mean of the worst 20% of episodes")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (column, stat, title) in zip(axes.flat, panels):
        for i, group in enumerate(order):
            color = group_color(group)
            values = models.loc[models["group"] == group, column].to_numpy()
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=22, color=color,
                       alpha=0.55, edgecolors="none", zorder=2)
            row = groups.loc[groups["group"] == group].iloc[0]
            center = row[f"{stat}_reward" if stat in ("mean", "iqm") else stat]
            low, high = row[f"{stat}_ci95_low"], row[f"{stat}_ci95_high"]
            ax.errorbar(i + 0.28, center, yerr=[[center - low], [high - center]], fmt="o", ms=6,
                        color=color, ecolor=INK_SECONDARY, elinewidth=1.2, capsize=3, zorder=3)
        ax.set_xticks(range(len(order)), order, rotation=20, ha="right")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("Episode reward (sum over steps)")
    fig.text(0.01, 0.01, "Dots: one trained model (seed), from its test episodes. "
             "Marker and bar: group statistic over seeds with 95% bootstrap CI.", fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_reward_distribution(episodes: pd.DataFrame, order: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    data = [episodes.loc[episodes["group"] == g, "episode_reward"].to_numpy() for g in order]
    box = ax.boxplot(data, patch_artist=True, widths=0.55, whis=(5, 95), showfliers=True,
                     flierprops={"marker": "o", "markersize": 3, "alpha": 0.4, "markeredgecolor": "none"},
                     medianprops={"color": INK, "linewidth": 1.2})
    for patch, flier, group in zip(box["boxes"], box["fliers"], order):
        patch.set_facecolor(group_color(group))
        patch.set_alpha(0.75)
        patch.set_edgecolor(group_color(group))
        flier.set_markerfacecolor(group_color(group))
    ax.set_xticks(range(1, len(order) + 1), order, rotation=20, ha="right")
    ax.set_ylabel("Episode reward (sum over steps)")
    ax.set_title("All test episodes, pooled over seeds", loc="left", fontsize=11)
    fig.text(0.01, 0.01, "Box: 25-75%, line: median, whiskers: 5-95%, dots: episodes outside that range.",
             fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def load_steps(result_dir: Path, episodes: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for (run, group), _ in episodes.groupby(["run", "group"]):
        steps = pd.read_csv(result_dir / "steps" / f"{run}.csv")
        frames.append(steps.assign(run=run, group=group))
    return pd.concat(frames, ignore_index=True)


def plot_step_rewards(steps: pd.DataFrame, order: list[str], out: Path) -> None:
    # All groups' mean per step in one plot; bands are in the per-group plots.
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for group in order:
        mean = steps[steps["group"] == group].groupby("step")["reward"].mean()
        ax.plot(mean.index, mean.to_numpy(), color=group_color(group), label=group)
    ax.set(xlabel="Step", ylabel="Reward")
    ax.set_title("Mean reward per step over all test episodes", loc="left", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out / "step_reward_mean.png")
    plt.close(fig)

    for group in order:
        data = steps[steps["group"] == group]
        per_episode = data.pivot_table(index="step", columns=["run", "episode"], values="reward")
        mean, std = per_episode.mean(axis=1), per_episode.std(axis=1, ddof=0)
        n_models, n_episodes = data["run"].nunique(), per_episode.shape[1]
        color = group_color(group)

        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        left.plot(per_episode.index, per_episode.to_numpy(), color=color, alpha=min(0.5, 8 / n_episodes),
                  linewidth=0.6)
        left.set_title(f"{group}: every episode ({n_models} seeds x {n_episodes // n_models} episodes)",
                       loc="left", fontsize=11)
        right.fill_between(mean.index, mean - 2 * std, mean + 2 * std, color=color, alpha=0.25,
                           linewidth=0, label="Mean ± 2 std")
        right.plot(mean.index, mean.to_numpy(), color=color, label="Mean")
        right.set_title(f"{group}: mean per step ± 2 std", loc="left", fontsize=11)
        right.legend(loc="upper right")
        for ax in (left, right):
            ax.set_xlabel("Step")
        left.set_ylabel("Reward")
        fig.tight_layout()
        fig.savefig(out / f"step_reward_{slug(group)}.png")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", help="Output folder of evaluate_runs.py")
    parser.add_argument("--out", help="Where to save PNGs (default: <result_dir>/plots)")
    args = parser.parse_args()

    apply_style()
    result_dir = Path(args.result_dir)
    out = Path(args.out) if args.out else result_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    episodes = pd.read_csv(result_dir / "episodes.csv")
    models = pd.read_csv(result_dir / "summary_models.csv")
    groups = pd.read_csv(result_dir / "summary_groups.csv")
    order = order_groups(episodes["group"])

    plot_reward_by_group(models, groups, order, out / "reward_by_group.png")
    plot_reward_distribution(episodes, order, out / "reward_distribution.png")
    if (result_dir / "steps").is_dir():
        plot_step_rewards(load_steps(result_dir, episodes), order, out)
    print(f"Plots saved to {out}")
