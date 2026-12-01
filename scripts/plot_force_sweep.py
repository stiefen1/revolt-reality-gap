"""Plot RARL's expected return improvement over PPO against the adversary force limit used in training.

Reads one or more result folders of scripts/evaluate_runs.py, each evaluated
under one test condition (e.g. nominal, stronger current), and draws each RARL
group's expected return improvement over PPO at its force limit on --axis
(surge for the force sweep, yaw for the yaw sweep):

    improvement = 100 * (RARL expected return - PPO expected return) / PPO expected return   (%)

where a group's expected return is the mean over its seeds of each model's mean
episode reward. One line per test condition; the band is the 95% bootstrap
confidence interval of the improvement (PPO and RARL seeds resampled
independently). Every folder must contain the PPO models (evaluate them together
with the sweep via --job-ids).

--metric picks the per-model statistic instead of the expected return: cvar10 or
cvar20 (mean of each model's worst 10%/20% of episodes) or iqm_reward.

Writes <out>.png and <out>.csv (the improvement of each group with its force and CI).

Usage (each argument is <result folder>=<condition label>):
    python scripts/plot_force_sweep.py results/sweep/nominal=Nominal --out plots/sweep/force_nominal
    python scripts/plot_force_sweep.py results/sweep/nominal=Nominal \
        "results/sweep/current_0.5=Current 0.5 m/s" "results/sweep/wind_15=Wind 15 m/s" \
        --out plots/sweep/force_conditions
    python scripts/plot_force_sweep.py results/surge_sweep/nominal=Nominal \
        "results/surge_sweep/thrust_0.5=Thrust 0.5" --metric cvar10 --out plots/surge_sweep/force_cvar10
    python scripts/plot_force_sweep.py results/yaw_sweep/nominal=Nominal \
        "results/yaw_sweep/thrust_0.5=Thrust 0.5" --axis yaw --out plots/yaw_sweep/improvement_thrust
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import INK_SECONDARY, apply_style, force_limits

CONDITION_COLORS = ["#1c5cab", "#1f9e89", "#c2410c", "#7c3aed", "#52514e", "#ca8a04"]
METRICS = {"mean_reward": "Expected return", "iqm_reward": "IQM", "cvar10": "CVaR 10%", "cvar20": "CVaR 20%"}
AXES = {"surge": (0, "surge (N)"), "sway": (1, "sway (N)"), "yaw": (2, "yaw (Nm)")}


def axis_limit(label: str, axis: str) -> float:
    """Force limit of a RARL group on one axis."""
    return force_limits(label)[AXES[axis][0]]


def improvement_ci(rarl: np.ndarray, ppo: np.ndarray, statistic=np.mean, n_resamples: int = 10_000,
                   seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI of the improvement (%) of the RARL `statistic` over the seeds (mean by
    default) over the PPO one, resampling the seeds of both groups independently."""
    if len(rarl) < 2 or len(ppo) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    rarl_stats = statistic(rng.choice(rarl, size=(n_resamples, len(rarl))), axis=1)
    ppo_stats = statistic(rng.choice(ppo, size=(n_resamples, len(ppo))), axis=1)
    low, high = np.percentile(100 * (rarl_stats - ppo_stats) / ppo_stats, [2.5, 97.5])
    return float(low), float(high)


def improvements(result_dir: Path, column: str, axis: str = "surge") -> pd.DataFrame:
    """Improvement over PPO (%) of every RARL group in one evaluate_runs.py folder, for one
    per-model column of summary_models.csv (e.g. mean_reward, cvar10), averaged over seeds."""
    summary = result_dir / "summary_models.csv"
    if not summary.is_file():
        sys.exit(f"{summary} not found; run scripts/evaluate_runs.py --out {result_dir} first")
    models = pd.read_csv(summary)
    seeds = {group: rows[column].to_numpy() for group, rows in models.groupby("group")}
    if "PPO" not in seeds:
        sys.exit(f"No PPO group in {summary}; evaluate the PPO job together with the sweep")
    ppo = seeds["PPO"]
    rows = []
    for group, rarl in seeds.items():
        if group.startswith("RARL"):
            low, high = improvement_ci(rarl, ppo)
            rows.append({"group": group, "force": axis_limit(group, axis), "rarl": rarl.mean(),
                         "ppo": ppo.mean(), "improvement": 100 * (rarl.mean() - ppo.mean()) / ppo.mean(),
                         "ci95_low": low, "ci95_high": high})
    return pd.DataFrame(rows, columns=["group", "force", "rarl", "ppo", "improvement",
                                       "ci95_low", "ci95_high"]).sort_values("force")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", metavar="FOLDER=LABEL",
                        help="Result folder of evaluate_runs.py and its test condition label")
    parser.add_argument("--axis", choices=list(AXES), default="surge",
                        help="Force limit on the x-axis: surge (force sweep), yaw (yaw sweep) or prob (adversary probability)")
    parser.add_argument("--metric", choices=list(METRICS), default="mean_reward",
                        help="Per-model statistic to compare (column of summary_models.csv)")
    parser.add_argument("--title", help="Plot title (default: describes the axis)")
    parser.add_argument("--out", default="plots/force_sweep", help="Output path without extension")
    args = parser.parse_args()

    apply_style()
    frames = []
    for item in args.results:
        folder, sep, label = item.partition("=")
        if not sep:
            sys.exit(f"Expected <result folder>=<condition label>, got {item!r}")
        frames.append(improvements(Path(folder), args.metric, args.axis).assign(condition=label))
    groups = pd.concat(frames, ignore_index=True)
    if groups.empty:
        sys.exit("No RARL groups found in the given result folders")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    groups.to_csv(out.with_suffix(".csv"), index=False)

    conditions = list(dict.fromkeys(groups["condition"]))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    for i, condition in enumerate(conditions):
        rows = groups[groups["condition"] == condition]
        color = CONDITION_COLORS[i % len(CONDITION_COLORS)]
        ax.fill_between(rows["force"], rows["ci95_low"], rows["ci95_high"], color=color, alpha=0.15, linewidth=0)
        ax.plot(rows["force"], rows["improvement"], color=color, marker="o", markersize=5, label=condition)
    forces = sorted(groups["force"].unique())
    ax.set_xticks(forces, [f"{f:g}" for f in forces])
    title = args.title or f"RARL {METRICS[args.metric]} improvement over PPO against adversary {args.axis} limit"
    ax.set_title(title, loc="left", fontsize=11)
    # "RARL 10 N" groups have equal surge and sway limits; "RARL 10/5/0" groups name each limit.
    equal_surge_sway = args.axis == "surge" and not groups["group"].str.contains("/").any()
    ax.set_xlabel("Adversary force limit in training, surge/sway (N)" if equal_surge_sway
                  else f"Adversary limit in training, {AXES[args.axis][1]}")
    ax.set_ylabel(f"{METRICS[args.metric]} improvement over PPO (%)")
    if len(conditions) > 1:
        ax.legend(title="Test condition", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.text(0.01, 0.01, "Line: improvement of the seed means. Band: 95% bootstrap confidence interval.",
             fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out.with_suffix(".png"))
    print(f"Saved {out.with_suffix('.png')} and {out.with_suffix('.csv')}")
