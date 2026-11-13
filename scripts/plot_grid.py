"""Plot a RARL force-limit grid (surge x sway x yaw) against its PPO baseline.

Reads the evaluate_runs.py folders of one experiment (one per test condition,
e.g. results/force_grid/nominal, results/force_grid/thrust_0.5, ...), each with
the PPO models and every RARL grid setting, and computes each RARL model's
improvement over PPO in that condition:

    improvement = 100 * (model metric - PPO metric) / PPO metric   (%)

where the PPO metric is the mean over the PPO seeds, and the metric is the
model's mean episode reward (--metric mean_reward) or its CVaR 10% (cvar10).
"Overall" is the mean improvement over all test conditions; "off-nominal" over
all except nominal.

Writes into --out:
    grid_summary_<metric>.csv            improvement of every setting in every condition
    grid_effects_<metric>.png            effect of each axis, averaged over the other two
    grid_single_axis.png                 effect of each axis alone (the other two limits zero; 0 is "RARL 0 N"),
                                         one row per metric: expected return, IQM, CVaR 20%, CVaR 10%
    grid_tradeoff_<metric>.png           nominal improvement vs off-nominal improvement per setting
    grid_heatmap_<metric>_<cond>.png     surge x sway heatmap, one panel per yaw limit

Usage:
    python scripts/plot_grid.py results/force_grid --out plots/force_grid
    python scripts/plot_grid.py results/force_grid --metric cvar10 --out plots/force_grid
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import INK, INK_SECONDARY, PPO_COLOR, SURFACE, apply_style, force_limits

LEVELS = [0.0, 5.0, 10.0]  # Replaced in main by the limits found in the results (e.g. 0, 10, 20).
# Result folders that are test conditions: nominal, the model-error sweeps (scripts/run_robustness.py)
# and the domain randomization tests (domain_random, domain_random_env, domain_random_vessel).
CONDITION_PREFIXES = ("nominal", "current_", "wind_", "mass_", "damping_", "thrust_", "domain_random")
AXES = [("surge", "Surge limit (N)"), ("sway", "Sway limit (N)"), ("yaw", "Yaw limit (Nm)")]
# Key conditions for the effects plot and the heatmaps (folder name, label), in a fixed colour order.
KEY_CONDITIONS = [("nominal", "Nominal"), ("thrust_0.5", "Thrust 0.5"), ("damping_1.5", "Damping 1.5"),
                  ("mass_1.5", "Mass 1.5"), ("current_0.5", "Current 0.5 m/s"), ("wind_15", "Wind 15 m/s"),
                  ("domain_random_env", "DR environment"), ("domain_random_vessel", "DR vessel"),
                  ("domain_random", "DR combined")]
# One stern thruster weakened (run_robustness.py port/starboard sweeps): its own effects plot,
# kept out of CONDITION_PREFIXES so the overall and off-nominal means stay as before.
ONE_SIDED_CONDITIONS = [("nominal", "Nominal"), ("port_0.5", "Port 0.5"), ("starboard_0.5", "Starboard 0.5"),
                        ("port_0.75", "Port 0.75"), ("starboard_0.75", "Starboard 0.75")]
CONDITION_COLORS = ["#1c5cab", "#1f9e89", "#c2410c", "#7c3aed", "#52514e", "#ca8a04", "#0e7490", "#be185d",
                    "#4d7c0f"]
METRIC_NAMES = {"mean_reward": "expected return", "cvar10": "CVaR 10%"}
# Rows of the single-axis plot (columns of summary_models.csv).
SINGLE_AXIS_METRICS = {"mean_reward": "expected return", "iqm_reward": "IQM", "cvar20": "CVaR 20%",
                       "cvar10": "CVaR 10%"}
# Diverging: red (worse than PPO) - neutral grey - blue (better than PPO).
DIVERGING = LinearSegmentedColormap.from_list("worse_better", ["#b4442e", "#e7e6e1", "#1c5cab"])


def load(result_dir: Path, metric: str, prefixes: tuple[str, ...] = CONDITION_PREFIXES) -> pd.DataFrame:
    """One row per (condition, RARL model) with its force limits and improvement over PPO (%)."""
    rows = []
    for summary in sorted(result_dir.glob("*/summary_models.csv")):
        if not summary.parent.name.startswith(prefixes):  # e.g. an attack test is not a model error
            continue
        models = pd.read_csv(summary)
        ppo = models.loc[models["group"] == "PPO", metric]
        if ppo.empty:
            sys.exit(f"No PPO models in {summary}; evaluate the PPO baseline together with the grid")
        rarl = models[models["group"].str.startswith("RARL")].copy()
        rarl[["surge", "sway", "yaw"]] = [force_limits(g) for g in rarl["group"]]
        rarl["improvement"] = 100 * (rarl[metric] - ppo.mean()) / ppo.mean()
        rows.append(rarl.assign(condition=summary.parent.name))
    if not rows:
        sys.exit(f"No */summary_models.csv under {result_dir}")
    data = pd.concat(rows, ignore_index=True)
    if "nominal" not in set(data["condition"]):
        sys.exit(f"{result_dir}/nominal is missing")
    return data


def settings_table(data: pd.DataFrame) -> pd.DataFrame:
    """Mean improvement per setting (rows) and condition (columns), plus overall and off-nominal."""
    table = data.pivot_table(index=["surge", "sway", "yaw"], columns="condition", values="improvement", aggfunc="mean")
    table["overall"] = table.mean(axis=1)
    table["off_nominal"] = table.drop(columns=["nominal", "overall"]).mean(axis=1)
    seeds = data[data["condition"] == "nominal"].groupby(["surge", "sway", "yaw"])["seed"].nunique()
    return table.assign(n_seeds=seeds).reset_index()


def bootstrap_mean_ci(values: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n, len(values))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def draw_effects(axes, data: pd.DataFrame, conditions: list[tuple[str, str]], single_axis: bool = False) -> None:
    """Fill three panels (surge, sway, yaw): mean improvement at each level over all models with that level.
    With single_axis, only models whose other two limits are zero (one axis alone)."""
    for ax, (axis, xlabel) in zip(axes, AXES):
        ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
        others = [a for a, _ in AXES if a != axis]
        for i, (cond, label) in enumerate(conditions):
            rows = data[data["condition"] == cond]
            if single_axis:
                rows = rows[(rows[others[0]] == 0) & (rows[others[1]] == 0)]
            means, lows, highs = [], [], []
            for level in LEVELS:
                values = rows.loc[rows[axis] == level, "improvement"].to_numpy()
                means.append(values.mean())
                low, high = bootstrap_mean_ci(values)
                lows.append(low)
                highs.append(high)
            color = CONDITION_COLORS[i]
            ax.fill_between(LEVELS, lows, highs, color=color, alpha=0.12, linewidth=0)
            ax.plot(LEVELS, means, color=color, marker="o", markersize=5, label=label)
        ax.set_xticks(LEVELS, [f"{v:g}" for v in LEVELS])
        ax.set_xlabel(xlabel)


def plot_effects(data: pd.DataFrame, conditions: list[tuple[str, str]], metric: str, out: Path) -> None:
    """Effect of each axis, averaged over the other two limits."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    draw_effects(axes, data, conditions)
    axes[0].set_ylabel(f"Improvement over PPO, {METRIC_NAMES[metric]} (%)")
    axes[-1].legend(title="Test condition", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle(f"Effect of each adversary limit on {METRIC_NAMES[metric]}, averaged over the other two limits",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, "Line: mean over all RARL models with that limit. Band: 95% bootstrap confidence interval "
             "over those models (PPO's own uncertainty not included).", fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out)
    plt.close(fig)


def plot_single_axis(result_dir: Path, conditions: list[tuple[str, str]], out: Path) -> None:
    """Effect of each axis alone (other two limits zero), one row per metric."""
    fig, axes = plt.subplots(len(SINGLE_AXIS_METRICS), 3, figsize=(13, 3.4 * len(SINGLE_AXIS_METRICS)),
                             sharey="row", sharex="col")
    for row, (metric, name) in zip(axes, SINGLE_AXIS_METRICS.items()):
        draw_effects(row, load(result_dir, metric), conditions, single_axis=True)
        row[0].set_ylabel(f"Improvement over PPO,\n{name} (%)")
    for ax in axes[:-1].flat:
        ax.set_xlabel("")
    axes[0, -1].legend(title="Test condition", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("Effect of each adversary limit alone (other two limits zero)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.005, "Line: mean over the seeds of that setting; 0 is RARL trained without force. Band: 95% "
             "bootstrap confidence interval over those seeds (PPO's own uncertainty not included).",
             fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.015, 1, 0.98))
    fig.savefig(out)
    plt.close(fig)


def plot_tradeoff(table: pd.DataFrame, metric: str, out: Path) -> None:
    """Cost (nominal) against benefit (off-nominal): one point per setting, PPO at the origin."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.axvline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.scatter(table["nominal"], table["off_nominal"], s=36, color="#1c5cab", edgecolor=SURFACE, linewidth=1.5,
               zorder=3, label="RARL setting [surge/sway/yaw]")
    ax.scatter([0], [0], s=60, color=PPO_COLOR, edgecolor=SURFACE, linewidth=1.5, zorder=4, label="PPO")
    for _, row in table.iterrows():
        ax.annotate(f"{row.surge:g}/{row.sway:g}/{row.yaw:g}", (row["nominal"], row["off_nominal"]),
                    xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK_SECONDARY)
    ax.set_xlabel(f"Improvement over PPO without model error (nominal), {METRIC_NAMES[metric]} (%)")
    ax.set_ylabel(f"Mean improvement over PPO under model errors, {METRIC_NAMES[metric]} (%)")
    ax.set_title("Cost and benefit of each adversary setting (top right: better than PPO in both)",
                 loc="left", fontsize=11)
    ax.grid(True, axis="both")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_heatmap(table: pd.DataFrame, column: str, title: str, metric: str, out: Path) -> None:
    """surge (x) x sway (y) heatmap of one column, one panel per yaw limit, shared symmetric colour scale."""
    limit = max(float(np.nanmax(np.abs(table[column]))), 1e-9)
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(4 * len(LEVELS), 4.0))
    for ax, yaw in zip(axes, LEVELS):
        grid = (table[table["yaw"] == yaw].pivot(index="sway", columns="surge", values=column)
                .reindex(index=LEVELS, columns=LEVELS))
        image = ax.imshow(grid.to_numpy(), cmap=DIVERGING, vmin=-limit, vmax=limit, origin="lower")
        for i, sway in enumerate(LEVELS):
            for j, surge in enumerate(LEVELS):
                value = grid.loc[sway, surge]
                if np.isfinite(value):
                    strong = abs(value) > 0.6 * limit
                    ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=9,
                            color=SURFACE if strong else INK)
        ax.set_xticks(range(len(LEVELS)), [f"{v:g}" for v in LEVELS])
        ax.set_yticks(range(len(LEVELS)), [f"{v:g}" for v in LEVELS])
        ax.set_xlabel("Surge limit (N)")
        ax.set_title(f"Yaw limit {yaw:g} Nm", fontsize=10)
        ax.grid(False)
    axes[0].set_ylabel("Sway limit (N)")
    bar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label(f"Improvement over PPO, {METRIC_NAMES[metric]} (%)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", help="Folder with one evaluate_runs.py folder per test condition")
    parser.add_argument("--metric", choices=list(METRIC_NAMES), default="mean_reward")
    parser.add_argument("--out", required=True, help="Output folder, e.g. plots/force_grid")
    args = parser.parse_args()

    apply_style()
    data = load(Path(args.result_dir), args.metric)
    LEVELS = sorted(set(data["surge"]) | set(data["sway"]) | set(data["yaw"]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = settings_table(data)
    table.to_csv(out / f"grid_summary_{args.metric}.csv", index=False)

    available = set(data["condition"])
    conditions = [(c, label) for c, label in KEY_CONDITIONS if c in available]
    plot_effects(data, conditions, args.metric, out / f"grid_effects_{args.metric}.png")
    plot_single_axis(Path(args.result_dir), conditions, out / "grid_single_axis.png")
    plot_tradeoff(table, args.metric, out / f"grid_tradeoff_{args.metric}.png")
    if any((Path(args.result_dir) / c).is_dir() for c, _ in ONE_SIDED_CONDITIONS[1:]):
        one_sided = load(Path(args.result_dir), args.metric, ("nominal", "port_", "starboard_"))
        plot_effects(one_sided, [(c, label) for c, label in ONE_SIDED_CONDITIONS if c in set(one_sided["condition"])],
                     args.metric, out / f"grid_effects_{args.metric}_one_sided.png")
    heatmaps = [("overall", "Mean over all test conditions")] + conditions
    for column, label in heatmaps:
        plot_heatmap(table, column, f"Improvement over PPO ({METRIC_NAMES[args.metric]}): {label}", args.metric,
                     out / f"grid_heatmap_{args.metric}_{column}.png")
    best = table.sort_values("overall", ascending=False).head(5)
    print(f"Saved grid plots and grid_summary_{args.metric}.csv in {out}")
    print(f"Top settings by overall improvement ({METRIC_NAMES[args.metric]}):")
    print(best[["surge", "sway", "yaw", "n_seeds", "nominal", "off_nominal", "overall"]].round(1).to_string(index=False))
