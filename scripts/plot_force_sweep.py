"""Plot RARL's expected return against the adversary force limit used in training.

Usage:
    python scripts/plot_force_sweep.py results/sweep/nominal --out plots/sweep/force_nominal.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import group_force

parser = argparse.ArgumentParser()
parser.add_argument("result_dir", help="Output folder of evaluate_runs.py")
parser.add_argument("--out", default="plots/force_sweep.png")
args = parser.parse_args()

groups = pd.read_csv(Path(args.result_dir) / "summary_groups.csv")
rarl = groups[groups["group"].str.startswith("RARL")].copy()
rarl["force"] = rarl["group"].map(group_force)  # "RARL 20 N" -> 20.0
rarl = rarl.sort_values("force")

plt.plot(rarl["force"], rarl["mean_reward"], marker="o")
plt.fill_between(rarl["force"], rarl["mean_ci95_low"], rarl["mean_ci95_high"], alpha=0.2)
plt.xticks(rarl["force"])
plt.xlabel("Adversary force limit in training (N)")
plt.ylabel("Expected return (mean episode reward)")
plt.title("Mean over seeds, band: 95% bootstrap CI")
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(args.out, dpi=150)
print(f"Saved {args.out}")
