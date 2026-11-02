"""Collect every test condition of one experiment into one table (e.g. for an appendix).

Reads every evaluate_runs.py folder under <experiment> (nominal, current_0.2, ...)
and writes one row per test condition and group with the mean, IQM, CVaR 20% and
CVaR 10% over seeds, each with its 95% bootstrap confidence interval (from
summary_groups.csv), and the probability of improvement over PPO (Agarwal et al., 2021):

    P(RARL > PPO) = probability that a random RARL seed has a higher mean episode reward
                    than a random PPO seed (ties count half)

with its 95% bootstrap CI (the seeds of both groups resampled independently).
0.5 means no difference; the CI excluding 0.5 means a clear difference.

Writes <out>.csv (all numbers) and <out>.md (rounded, "value [low, high]").

Usage:
    python scripts/make_table.py results/long_02 --out plots/long_02/table
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import order_groups

# (column prefix in summary_groups.csv, label in the table)
METRICS = [("mean", "Mean"), ("iqm", "IQM"), ("cvar20", "CVaR 20%"), ("cvar10", "CVaR 10%")]


def prob_improvement(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y) over all pairs of seeds, ties counting half (Mann-Whitney U / (n * m))."""
    return float(np.mean((x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])))


def prob_improvement_ci(x: np.ndarray, y: np.ndarray, n_resamples: int = 2_000,
                        seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI of P(X > Y), resampling the seeds of both groups independently."""
    if len(x) < 2 or len(y) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    xs = rng.choice(x, size=(n_resamples, len(x)))
    ys = rng.choice(y, size=(n_resamples, len(y)))
    probs = np.mean((xs[:, :, None] > ys[:, None, :]) + 0.5 * (xs[:, :, None] == ys[:, None, :]), axis=(1, 2))
    low, high = np.percentile(probs, [2.5, 97.5])
    return float(low), float(high)


def condition_table(result_dir: Path) -> pd.DataFrame:
    """One row per group of one evaluate_runs.py folder, with P(group > PPO)."""
    groups = pd.read_csv(result_dir / "summary_groups.csv")
    models = pd.read_csv(result_dir / "summary_models.csv")
    seeds = {group: rows["mean_reward"].to_numpy() for group, rows in models.groupby("group")}
    columns = ["group", "n_seeds"] + [c for prefix, _ in METRICS
                                      for c in (f"{prefix}_reward" if prefix in ("mean", "iqm") else prefix,
                                                f"{prefix}_ci95_low", f"{prefix}_ci95_high")]
    table = groups[columns].copy()
    table["p_improvement"] = np.nan
    table["p_improvement_ci95_low"] = np.nan
    table["p_improvement_ci95_high"] = np.nan
    if "PPO" in seeds:
        for i, group in table["group"].items():
            if group != "PPO":
                table.loc[i, "p_improvement"] = prob_improvement(seeds[group], seeds["PPO"])
                low, high = prob_improvement_ci(seeds[group], seeds["PPO"])
                table.loc[i, ["p_improvement_ci95_low", "p_improvement_ci95_high"]] = low, high
    table.insert(0, "condition", result_dir.name)
    return table.set_index("group").loc[order_groups(table["group"])].reset_index()


def condition_order(name: str) -> tuple:
    """Nominal first, then each sweep (current_0.2, ...) by its value."""
    if name == "nominal":
        return ("", 0.0)
    sweep, _, value = name.rpartition("_")
    try:
        return (sweep, float(value))
    except ValueError:  # Not a sweep, e.g. domain_random or attack.
        return (name, 0.0)


def markdown(table: pd.DataFrame) -> str:
    """Rounded "value [low, high]" cells, one row per condition and group."""
    rows = []
    for _, row in table.iterrows():
        cells = {"Condition": row["condition"], "Group": row["group"], "Seeds": int(row["n_seeds"])}
        for prefix, label in METRICS:
            value = row[f"{prefix}_reward" if prefix in ("mean", "iqm") else prefix]
            cells[label] = f"{value:.0f} [{row[f'{prefix}_ci95_low']:.0f}, {row[f'{prefix}_ci95_high']:.0f}]"
        p = row["p_improvement"]
        cells["P(> PPO)"] = ("" if np.isnan(p) else
                             f"{p:.2f} [{row['p_improvement_ci95_low']:.2f}, {row['p_improvement_ci95_high']:.2f}]")
        rows.append(cells)
    lines = pd.DataFrame(rows).astype(str)
    header = "| " + " | ".join(lines.columns) + " |"
    rule = "|" + "|".join("---" for _ in lines.columns) + "|"
    return "\n".join([header, rule] + ["| " + " | ".join(r) + " |" for r in lines.to_numpy()]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="Folder with one evaluate_runs.py folder per test condition")
    parser.add_argument("--out", default="plots/table", help="Output path without extension")
    args = parser.parse_args()

    folders = [d for d in Path(args.experiment).iterdir()
               if (d / "summary_groups.csv").is_file() and (d / "summary_models.csv").is_file()]
    if not folders:
        sys.exit(f"No evaluate_runs.py folders in {args.experiment}")
    table = pd.concat([condition_table(d) for d in sorted(folders, key=lambda d: condition_order(d.name))],
                      ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".md").write_text(markdown(table))
    print(f"Saved {out.with_suffix('.csv')} and {out.with_suffix('.md')}")
