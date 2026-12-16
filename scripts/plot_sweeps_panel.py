"""All robustness sweeps of one experiment in one figure: mean return and CVaR 10% against each condition.

Each sweep gets two panels, the mean on top and CVaR 10% below, with one line per group and its 95%
bootstrap CI band from summary_groups.csv. Sweeps whose folders are missing are skipped. The nominal
test is the point at 1 (scales) or at the calm base's 0 m/s (current, wind).

    python scripts/plot_sweeps_panel.py results/confirm --out plots/confirm/robustness_panel.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

# (title, x-axis label, [(folder, x value)]). "nominal" is the calm base (no current or wind).
SWEEPS = [
    ("Thrust", "Thrust scale", [("thrust_0.5", 0.5), ("thrust_0.625", 0.625), ("thrust_0.75", 0.75),
                                       ("thrust_0.875", 0.875), ("nominal", 1.0)]),
    ("Damping", "Damping scale", [("damping_0.5", 0.5), ("damping_0.75", 0.75), ("nominal", 1.0),
                                  ("damping_1.25", 1.25), ("damping_1.5", 1.5)]),
    ("One thruster", "Port thrust scale", [("port_0.5", 0.5), ("port_0.625", 0.625), ("port_0.75", 0.75),
                                                  ("port_0.875", 0.875), ("nominal", 1.0)]),
    ("Mass", "Mass scale", [("mass_0.5", 0.5), ("mass_0.75", 0.75), ("nominal", 1.0),
                            ("mass_1.25", 1.25), ("mass_1.5", 1.5)]),
    ("Current", "Maximum current speed (m/s)", [("nominal", 0.0), ("current_0.1", 0.1), ("current_0.2", 0.2),
                                                ("current_0.3", 0.3), ("current_0.4", 0.4), ("current_0.5", 0.5)]),
    ("Wind", "Maximum wind speed (m/s)", [("nominal", 0.0), ("wind_5", 5.0), ("wind_7.5", 7.5), ("wind_10", 10.0),
                                          ("wind_12.5", 12.5), ("wind_15", 15.0)]),
]
METRICS = [("mean_reward", "mean_ci95", "Mean return"), ("cvar10", "cvar10_ci95", "CVaR$_{10}$")]
COLUMNS = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="experiment results folder, e.g. results/confirm")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    ps.apply_style()
    sweeps = [s for s in SWEEPS if all((args.results / f / "summary_groups.csv").exists() for f, _ in s[2])]
    rows = -(-len(sweeps) // COLUMNS) * len(METRICS)
    fig, axes = plt.subplots(rows, COLUMNS, figsize=(11, 2.4 * rows), squeeze=False)
    groups = None
    for n, (title, xlabel, points) in enumerate(sweeps):
        table = pd.concat([pd.read_csv(args.results / f / "summary_groups.csv").assign(x=x) for f, x in points])
        groups = ps.order_groups(table.group)
        for m, (col, ci, ylabel) in enumerate(METRICS):
            ax = axes[(n // COLUMNS) * len(METRICS) + m, n % COLUMNS]
            for g in groups:
                d = table[table.group == g].sort_values("x")
                c = ps.group_color(g)
                ax.plot(d.x, d[col], marker="o", ms=3, color=c, label=ps.display_label(g))
                ax.fill_between(d.x, d[f"{ci}_low"], d[f"{ci}_high"], color=c, alpha=0.15, lw=0)
            if m == 0:
                ax.set_title(title, loc="left")
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(xlabel)
            if n % COLUMNS == 0:
                ax.set_ylabel(ylabel)
    for ax in axes.flat[len(sweeps) * len(METRICS):]:
        ax.set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
