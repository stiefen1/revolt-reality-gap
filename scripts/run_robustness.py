"""Run the robustness tests: evaluate all models under stronger current and wind, then plot.

The port/starboard sweeps (one stern thruster weakened) run only when named in --sweeps.

For every sweep (current, wind) and every strength, runs scripts/evaluate_runs.py
with that condition, then scripts/plot_robustness.py to combine the strengths into
one figure per sweep. The strength equal to the test config's own value is the
nominal test and reuses <results>/nominal. Finished conditions are skipped, so an
interrupted run continues where it stopped.

Writes:
    <results>/<sweep>_<value>/     one evaluate_runs.py folder per condition
    <plots>/robustness_<sweep>.png/.csv

Usage (from the repository root):
    python scripts/run_robustness.py
    python scripts/run_robustness.py --sweeps current
    python scripts/run_robustness.py --current 0.1 0.3 0.6 --wind 5 10 20
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.configs import load_config

SCRIPTS = Path(__file__).resolve().parent
# name: (config key, default strengths, x-axis label)
SWEEPS = {
    "current": (["env.odm.current.speed.max"], [0.1, 0.2, 0.3, 0.4, 0.5], "Maximum current speed (m/s)"),
    "wind": (["env.odm.wind.speed.max"], [5.0, 7.5, 10.0, 12.5, 15.0], "Maximum wind speed (m/s)"),
    "mass": (["env.odm.vessel.mass_scale.min", "env.odm.vessel.mass_scale.max"],
             [0.5, 0.75, 1.0, 1.25, 1.5], "Mass scale"),
    "damping": (["env.odm.vessel.damping_scale.min", "env.odm.vessel.damping_scale.max"],
                [0.5, 0.75, 1.0, 1.25, 1.5], "Damping scale"),
    "thrust": (["env.odm.vessel.thrust_scale.min", "env.odm.vessel.thrust_scale.max"],
        [0.5, 0.625, 0.75, 0.875, 1.0], "Thruster efficiency"),
    # One stern thruster weakened, the other at full efficiency (not in the default --sweeps).
    "port": (["env.odm.vessel.port_thrust_scale.min", "env.odm.vessel.port_thrust_scale.max"],
             [0.5, 0.625, 0.75, 0.875, 1.0], "Port thruster efficiency"),
    "starboard": (["env.odm.vessel.starboard_thrust_scale.min", "env.odm.vessel.starboard_thrust_scale.max"],
                  [0.5, 0.625, 0.75, 0.875, 1.0], "Starboard thruster efficiency"),
}
DEFAULT_SWEEPS = ["current", "wind", "mass", "damping", "thrust"]


def config_value(cfg: dict, key: str) -> float:
    for part in key.split("."):
        cfg = cfg[part]
    return float(cfg)


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweeps", nargs="+", choices=list(SWEEPS), default=DEFAULT_SWEEPS)
    for name, (_, values, _) in SWEEPS.items():
        parser.add_argument(f"--{name}", nargs="+", type=float, default=values,
                            help=f"Strengths for the {name} sweep (default: {values})")
    parser.add_argument("--models", default="models")
    parser.add_argument("--test-config", default="configs/test.yaml")
    parser.add_argument("--results", default="results", help="Parent folder for the result folders")
    parser.add_argument("--plots", default="plots", help="Folder for the robustness figures")
    parser.add_argument("--job-ids", nargs="*", help="Passed to evaluate_runs.py")
    parser.add_argument("--experiments", nargs="*", help="Passed to evaluate_runs.py")
    parser.add_argument("--seeds", nargs="*", help="Passed to evaluate_runs.py")
    parser.add_argument("--groups", nargs="*", help="Passed to evaluate_runs.py")
    parser.add_argument("--workers", type=int, help="Passed to evaluate_runs.py")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="Extra overrides for every condition, e.g. evaluation.n_episodes=10")
    args = parser.parse_args()

    test_cfg = load_config(Path(args.test_config))
    common = ["--models", args.models, "--test-config", args.test_config]
    if args.job_ids:
        common += ["--job-ids", *args.job_ids]
    if args.experiments:
        common += ["--experiments", *args.experiments]
    if args.seeds:
        common += ["--seeds", *args.seeds]
    if args.groups:
        common += ["--groups", *args.groups]
    if args.workers:
        common += ["--workers", str(args.workers)]
    results = Path(args.results)

    for name in args.sweeps:
        keys, _, xlabel = SWEEPS[name]
        nominal = config_value(test_cfg, keys[0])
        folders = []
        for value in sorted(getattr(args, name)):
            if value == nominal:
                folder = results / "nominal"
                overrides = list(args.set)
            else:
                folder = results / f"{name}_{value:g}"
                overrides = [*(f"{key}={value:g}" for key in keys), *args.set]

            if (folder / "summary_groups.csv").is_file():
                print(f"\n{folder} already evaluated; skipping")
            else:
                run([sys.executable, str(SCRIPTS / "evaluate_runs.py"), *common, "--out", str(folder),
                     *(["--set", *overrides] if overrides else [])])
            folders.append(f"{folder}={value:g}")

        out = Path(args.plots) / f"robustness_{name}"
        run([sys.executable, str(SCRIPTS / "plot_robustness.py"), *folders, "--xlabel", xlabel, "--out", str(out)])

        table = pd.read_csv(out.with_suffix(".csv"))
        pivot = table.pivot_table(index="condition", columns="group", values=["mean_reward", "cvar10"])
        print(f"\n{name}: mean episode reward and CVaR 10% per strength")
        print(pivot.round(0).to_string())
