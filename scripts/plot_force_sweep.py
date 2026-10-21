"""Plot RARL's expected return improvement over PPO against the adversary force limit used in training.

Reads one or more result folders of scripts/evaluate_runs.py, each evaluated
under one test condition (e.g. nominal, stronger current), and draws each RARL
group's expected return improvement over PPO at its surge force limit:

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
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import INK_SECONDARY, apply_style, group_force

CONDITION_COLORS = ["#1c5cab", "#1f9e89", "#c2410c", "#7c3aed", "#52514e"]


def improvements(result_dir: Path, column: str) -> pd.DataFrame:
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
        "force": rarl.index.map(group_force),
        "rarl": rarl[column].to_numpy(),
        "ppo": ppo,
        "improvement": (100 * (rarl[column] - ppo) / ppo).to_numpy(),
    }).sort_values("force")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", metavar="FOLDER=LABEL",
                        help="Result folder of evaluate_runs.py and its test condition label")
    parser.add_argument("--out", default="plots/force_sweep", help="Output path without extension")
    args = parser.parse_args()

    apply_style()
    frames = []
    for item in args.results:
        folder, sep, label = item.partition("=")
        if not sep:
            sys.exit(f"Expected <result folder>=<condition label>, got {item!r}")
        frames.append(improvements(Path(folder), "mean_reward").assign(condition=label))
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
    ax.set_title("RARL expected return improvement over PPO against adversary force limit", loc="left", fontsize=11)
    ax.set_xlabel("Adversary force limit in training, surge/sway (N)")
    ax.set_ylabel("Expected return improvement over PPO (%)")
    if len(conditions) > 1:
        ax.legend(title="Test condition", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"))
    print(f"Saved {out.with_suffix('.png')} and {out.with_suffix('.csv')}")
