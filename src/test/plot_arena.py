"""
Visualize arena results produced by src/test/arena.py.

Usage:
    python -m src.test.plot_arena -r runs/arena/test                      # latest run in folder
    python -m src.test.plot_arena -r runs/arena/test/<timestamp>/results.npz --save
    python -m src.test.plot_arena -r runs/arena/test --exclude-agents NMPC-02 NMPC-04
    python -m src.test.plot_arena -r runs/arena/test --exclude-agents 0 1  # agent IDs also accepted
"""
from typing import Dict, Optional, Sequence, Tuple
import numpy as np, matplotlib.pyplot as plt, pathlib, argparse, math

METRICS: Dict[str, Tuple[str, bool]] = { # name -> (label, lower is better)
    "path_rmse": ("Path RMSE [m]", True),
    "path_max": ("Max path error [m]", True),
    "speed_rmse": ("Speed RMSE [m/s]", True),
    "mean_power": ("Mean power proxy [-]", True),
    "energy": ("Energy proxy [-]", True),
}
SCORE_METRICS = ("path_rmse", "speed_rmse", "energy")
CONDITIONS = {
    "wind_speed": "Wind speed [m/s]",
    "current_speed": "Current speed [m/s]",
    "target_speed": "Target speed [m/s]",
}


def find_results(path: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(path)
    if path.is_file():
        return path
    candidates = sorted(path.rglob("results.npz"))
    if not candidates:
        raise FileNotFoundError(f"No results.npz found in {path}")
    return candidates[-1] # timestamped folders -> last one is the most recent


def load(path: pathlib.Path) -> Dict[str, np.ndarray]:
    data = dict(np.load(path))
    failed = data["failed"].astype(bool)
    for m in METRICS:
        data[m] = np.where(failed, np.nan, data[m])
    return data


def exclude_agents(data: Dict[str, np.ndarray], agents: Sequence[str]) -> Dict[str, np.ndarray]:
    """Exclude exact agent names or IDs, preserving all rounds and their conditions."""
    names = data["agent_names"]
    ids = data["agent_ids"].astype(str)
    keep = np.ones(len(names), dtype=bool)
    for agent in agents:
        matches = (names == agent) | (ids == agent)
        if not np.any(matches):
            available = ", ".join(f"{name} (id={agent_id})" for name, agent_id in zip(names, ids))
            raise ValueError(f"Unknown agent {agent!r}. Available agents: {available}")
        keep &= ~matches
    if not np.any(keep):
        raise ValueError("Cannot exclude all agents; keep at least one agent to plot.")
    agent_keys = (*METRICS, "duration", "psf_intervention", "failed", "agent_ids", "agent_names")
    return {key: value[keep] if key in agent_keys else value for key, value in data.items()}


def print_summary(data: Dict[str, np.ndarray]) -> None:
    names = data["agent_names"]
    header = f"{'agent':<15}" + "".join(f"{m:>24}" for m in METRICS) + f"{'failed':>9}"
    print(header + "\n" + "-" * len(header))
    for i, name in enumerate(names):
        cells = "".join(f"{np.nanmean(data[m][i]):>12.3f} +/- {np.nanstd(data[m][i]):<7.3f}" for m in METRICS)
        print(f"{name:<15}{cells}{int(data['failed'][i].sum()):>9d}")
    if "psf_intervention" in data:
        for i, name in enumerate(names):
            if np.any(np.isfinite(data["psf_intervention"][i])):
                print(f"[PSF] {name}: intervened {100 * np.nanmean(data['psf_intervention'][i]):.1f}% of the time")


def plot_distributions(data: Dict[str, np.ndarray], colors) -> plt.Figure:
    names = data["agent_names"]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 4))
    for ax, (m, (label, _)) in zip(axes, METRICS.items()):
        values = [v[~np.isnan(v)] for v in data[m]]
        parts = ax.violinplot(values, showmedians=True, showextrema=False)
        for body, c in zip(parts["bodies"], colors): # type: ignore
            body.set_facecolor(c)
            body.set_alpha(0.5)
        for i, v in enumerate(values):
            ax.scatter(np.full(len(v), i + 1) + np.random.uniform(-0.08, 0.08, len(v)), v, s=6, color=colors[i], alpha=0.6)
        ax.set_xticks(range(1, len(names) + 1), names, rotation=20)
        ax.set_title(label)
        ax.grid(alpha=0.3)
    fig.suptitle("Metric distributions over rounds")
    fig.tight_layout()
    return fig


def plot_tradeoff(data: Dict[str, np.ndarray], colors) -> plt.Figure:
    """Accuracy vs power: each dot is a round, cross is the agent mean."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, acc in zip(axes, ("path_rmse", "speed_rmse")):
        for i, name in enumerate(data["agent_names"]):
            ax.scatter(data["energy"][i], data[acc][i], s=12, alpha=0.4, color=colors[i])
            ax.scatter(np.nanmean(data["energy"][i]), np.nanmean(data[acc][i]), s=150, marker="X",
                       color=colors[i], edgecolor="k", label=name)
        ax.set_xlabel(METRICS["energy"][0])
        ax.set_ylabel(METRICS[acc][0])
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Tracking accuracy vs. energy (lower-left is better)")
    fig.tight_layout()
    return fig


def plot_conditions(data: Dict[str, np.ndarray], colors, n_bins: int = 5) -> plt.Figure:
    """Binned mean (± std) of each metric against the sampled environmental conditions."""
    rows = ("path_rmse", "speed_rmse", "mean_power")
    fig, axes = plt.subplots(len(rows), len(CONDITIONS), figsize=(4.5 * len(CONDITIONS), 3.2 * len(rows)), sharex="col")
    for j, (cond, cond_label) in enumerate(CONDITIONS.items()):
        x = data[cond]
        edges = np.linspace(x.min(), x.max(), n_bins + 1)
        idx = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)
        centers = 0.5 * (edges[1:] + edges[:-1])
        for r, m in enumerate(rows):
            ax = axes[r, j]
            for i, name in enumerate(data["agent_names"]):
                y = data[m][i]
                mean = np.array([np.nanmean(y[idx == b]) if np.any(idx == b) else np.nan for b in range(n_bins)])
                std = np.array([np.nanstd(y[idx == b]) if np.any(idx == b) else np.nan for b in range(n_bins)])
                ax.scatter(x, y, s=6, alpha=0.25, color=colors[i])
                ax.plot(centers, mean, "-o", color=colors[i], label=name, ms=4)
                ax.fill_between(centers, mean - std, mean + std, color=colors[i], alpha=0.15)
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(METRICS[m][0])
            if r == len(rows) - 1:
                ax.set_xlabel(cond_label)
    axes[0, 0].legend()
    fig.suptitle("Robustness to environmental conditions")
    fig.tight_layout()
    return fig


def plot_head_to_head(data: Dict[str, np.ndarray], colors) -> plt.Figure:
    """Fraction of rounds each agent is the best one, per metric (paired comparison on identical rounds)."""
    names = data["agent_names"]
    fig, ax = plt.subplots(figsize=(1.8 * len(SCORE_METRICS) + 3, 4))
    width = 0.8 / len(names)
    for k, m in enumerate(SCORE_METRICS):
        values = data[m]
        valid = ~np.all(np.isnan(values), axis=0)
        best = np.nanargmin(values[:, valid], axis=0)
        win_rate = np.array([np.mean(best == i) for i in range(len(names))])
        for i in range(len(names)):
            ax.bar(k + (i - (len(names) - 1) / 2) * width, win_rate[i], width, color=colors[i], label=names[i] if k == 0 else None)
    ax.set_xticks(range(len(SCORE_METRICS)), [METRICS[m][0] for m in SCORE_METRICS])
    ax.set_ylabel("Win rate (fraction of rounds)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    ax.set_title("Head-to-head: best agent per round")
    fig.tight_layout()
    return fig


def plot_per_round(data: Dict[str, np.ndarray], colors) -> plt.Figure:
    """Metric of each agent at each round, rounds sorted by difficulty (mean path RMSE across agents)."""
    order = np.argsort(np.nanmean(data["path_rmse"], axis=0))
    fig, axes = plt.subplots(len(SCORE_METRICS), 1, figsize=(10, 2.6 * len(SCORE_METRICS)), sharex=True)
    for ax, m in zip(axes, SCORE_METRICS):
        for i, name in enumerate(data["agent_names"]):
            ax.plot(data[m][i, order], "-o", ms=3, lw=1, color=colors[i], label=name)
        ax.set_ylabel(METRICS[m][0])
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[-1].set_xlabel("Round (sorted by difficulty)")
    fig.suptitle("Per-round comparison")
    fig.tight_layout()
    return fig


def main(results: str, save: bool = False, show: bool = True,
         exclude: Optional[Sequence[str]] = None) -> None:
    path = find_results(results)
    print(f"Loading {path}")
    data = load(path)
    if exclude:
        data = exclude_agents(data, exclude)
    print_summary(data)

    n_agents = len(data['agent_names'])
    n_colors = math.ceil(n_agents / 10) * 10 # nearest larger multiple of 10
    colors = plt.get_cmap(f"tab{n_colors}").colors # type: ignore
    figs = {
        "distributions": plot_distributions(data, colors),
        "tradeoff": plot_tradeoff(data, colors),
        "conditions": plot_conditions(data, colors),
        "head_to_head": plot_head_to_head(data, colors),
        "per_round": plot_per_round(data, colors),
    }

    if save:
        for name, fig in figs.items():
            fig.savefig(path.parent / f"{name}.png", dpi=150)
        print(f"Figures saved to {path.parent}")
    if show:
        plt.show(block=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot arena results.")
    parser.add_argument("-r", "--results", type=str, default="runs/arena", help="results.npz file or folder (latest results.npz is used)")
    parser.add_argument("--save", action="store_true", help="save figures as .png next to results.npz")
    parser.add_argument("--no-show", action="store_true", help="do not open figure windows")
    parser.add_argument("--exclude-agents", nargs="+", default=[],
                        help="agent names or IDs to exclude from summaries and all plots (exact matches)")
    args = parser.parse_args()
    main(args.results, save=args.save, show=not args.no_show, exclude=args.exclude_agents)
