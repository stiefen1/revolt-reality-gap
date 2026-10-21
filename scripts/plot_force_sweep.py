"""Plot RARL's expected return improvement over PPO against the adversary force limit used in training.

Reads one or more result folders of scripts/evaluate_runs.py, each evaluated
under one test condition (e.g. nominal, stronger current), and draws each RARL
group's expected return improvement over PPO at its force limit on --axis
(surge for the force sweep, yaw for the yaw sweep):

    improvement = 100 * (RARL expected return - PPO expected return) / PPO expected return   (%)

where a group's expected return is the mean over its seeds of each model's mean
episode reward. One line per test condition. Every folder must contain the PPO
models (evaluate them together with the sweep via --job-ids).

Writes <out>.png and <out>.csv (the improvement of each group with its force).

Usage (each argument is <result folder>=<condition label>):
    python scripts/plot_force_sweep.py results/sweep/nominal=Nominal --out plots/sweep/force_nominal
    python scripts/plot_force_sweep.py results/sweep/nominal=Nominal \
        "results/sweep/current_0.5=Current 0.5 m/s" "results/sweep/wind_15=Wind 15 m/s" \
        --out plots/sweep/force_conditions
    python scripts/plot_force_sweep.py results/yaw_sweep/nominal=Nominal \
        "results/yaw_sweep/thrust_0.5=Thrust 0.5" --axis yaw --out plots/yaw_sweep/improvement_thrust
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import INK_SECONDARY, apply_style, group_limits

CONDITION_COLORS = ["#1c5cab", "#1f9e89", "#c2410c", "#7c3aed", "#52514e", "#b45309"]
AXES = {"surge": (0, "surge (N)"), "sway": (1, "sway (N)"), "yaw": (2, "yaw (Nm)")}


def axis_limit(label: str, axis: str) -> float:
    """Force limit of a RARL group on one axis; "RARL <f> N" means [f, f, 0.4 f]."""
    limits = group_limits(label)
    if len(limits) == 1:
        limits = (limits[0], limits[0], 0.4 * limits[0])
    return limits[AXES[axis][0]]


def improvements(result_dir: Path, column: str, axis: str = "surge") -> pd.DataFrame:
    """Improvement over PPO (%) of every RARL group in one evaluate_runs.py folder, for one column
    of summary_groups.csv (e.g. mean_reward, cvar10)."""
    summary = result_dir / "summary_groups.csv"
    if not summary.is_file():
        sys.exit(f"{summary} not found; run scripts/evaluate_runs.py --out {result_dir} first")
    groups = pd.read_csv(summary).set_index("group")
    if "PPO" not in groups.index:
        sys.exit(f"No PPO group in {summary}; evaluate the PPO job together with the sweep")
    ppo = groups.loc["PPO", column]
    rarl = groups[groups.index.str.startswith("RARL")]
    return pd.DataFrame({
        "group": rarl.index,
        "force": [axis_limit(g, axis) for g in rarl.index],
        "rarl": rarl[column].to_numpy(),
        "ppo": ppo,
        "improvement": (100 * (rarl[column] - ppo) / ppo).to_numpy(),
    }).sort_values("force")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", metavar="FOLDER=LABEL",
                        help="Result folder of evaluate_runs.py and its test condition label")
    parser.add_argument("--axis", choices=list(AXES), default="surge",
                        help="Force limit on the x-axis: surge (force sweep) or yaw (yaw sweep)")
    parser.add_argument("--title", help="Plot title (default: describes the axis)")
    parser.add_argument("--out", default="plots/force_sweep", help="Output path without extension")
    args = parser.parse_args()

    apply_style()
    frames = []
    for item in args.results:
        folder, sep, label = item.partition("=")
        if not sep:
            sys.exit(f"Expected <result folder>=<condition label>, got {item!r}")
        frames.append(improvements(Path(folder), "mean_reward", args.axis).assign(condition=label))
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
        ax.plot(rows["force"], rows["improvement"], color=CONDITION_COLORS[i % len(CONDITION_COLORS)],
                marker="o", markersize=5, label=condition)
    forces = sorted(groups["force"].unique())
    ax.set_xticks(forces, [f"{f:g}" for f in forces])
    title = args.title or f"RARL expected return improvement over PPO against adversary {args.axis} limit"
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("Adversary force limit in training, surge/sway (N)" if args.axis == "surge"
                  else f"Adversary limit in training, {AXES[args.axis][1]}")
    ax.set_ylabel("Expected return improvement over PPO (%)")
    if len(conditions) > 1:
        ax.legend(title="Test condition", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"))
    print(f"Saved {out.with_suffix('.png')} and {out.with_suffix('.csv')}")
