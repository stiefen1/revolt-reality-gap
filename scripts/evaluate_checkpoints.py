"""Evaluate saved training checkpoints on the fixed test episodes (RARL paper, Fig. 2).

Every checkpoint is tested exactly like a final model in scripts/evaluate_runs.py:
same test episodes, no adversary. This gives the test performance at several
points during training, a fair learning curve for both PPO and RARL.

Checkpoints:
    PPO:  checkpoints/PPO/<run>/<name>_<steps>_steps.zip   (every 20,480 steps)
    RARL: checkpoints/RARL_PPO/<run>/round_<k>/protagonist.zip   (step = k x protagonist steps per round)

Stable-Baselines3 saves a PPO checkpoint before the policy update on its last
rollout, so it is one update (2,048 steps) behind its label; negligible on a
learning curve. RARL checkpoints are saved after the round, so they match.

Every checkpoint is evaluated, i.e. every RARL iteration as in the paper (--every n: every n-th).
Writes <out>/checkpoints.csv with one row per (run, step): its expected return.
Finished checkpoints are kept in <out>/episodes/, so an interrupted run can be resumed.

Usage (from the repository root):
    python scripts/evaluate_checkpoints.py --job-ids 25620786 25620787 --out results/long_02/learning_curve
"""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_runs import evaluate_run
from plot_style import group_label
from src.utils.configs import apply_overrides, load_config, load_model_config


def find_checkpoints(checkpoints_dir: Path, job_ids: set[str] | None, every: int,
                     experiments: set[str] | None = None) -> list[dict]:
    """One entry per checkpoint to evaluate; job_ids / experiments select runs as in evaluate_runs.py."""
    checkpoints = []
    for info_path in sorted(checkpoints_dir.rglob("run_info.json")):
        info = json.loads(info_path.read_text())
        if job_ids and str(info.get("slurm_array_job_id")) not in job_ids:
            continue
        run_dir = info_path.parent
        rounds = sorted(run_dir.glob("round_*/protagonist.zip"))
        if rounds:  # RARL: one protagonist per round.
            config = load_model_config(rounds[0])
            steps_per_round = int(float(config["rl"]["rarl"]["protagonist_timesteps"]))
            found = [(int(p.parent.name.split("_")[1]) * steps_per_round, p) for p in rounds]
            method, algorithm = "RARL", config["rl"]["protagonist"]["alg"]["name"]
        else:  # PPO: <name>_<steps>_steps.zip
            found = [(int(re.search(r"_(\d+)_steps", p.name)[1]), p) for p in run_dir.glob("*_steps.zip")]
            if not found:
                continue
            config = load_model_config(found[0][1])
            method = algorithm = config["rl"]["alg"]["name"]
        if experiments and config.get("project", {}).get("experiment_name") not in experiments:
            continue
        found.sort()
        run = "_".join(run_dir.relative_to(checkpoints_dir).parts)
        for step, path in found[every - 1::every]:  # Every n-th checkpoint, ending with the last one.
            checkpoints.append({"run": run, "name": f"{run}_{step}", "step": step, "seed": info.get("seed"),
                                "group": group_label(method, info.get("force_limits"), info.get("adversary_prob")),
                                "algorithm": algorithm, "model_path": str(path)})
    return checkpoints


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", default="checkpoints", help="Folder searched for run_info.json")
    parser.add_argument("--job-ids", nargs="*", help="Only runs from these SLURM array job IDs")
    parser.add_argument("--experiments", nargs="*",
                        help="Only runs with these experiment names (project.experiment_name), e.g. ppo_yaw_sweep")
    parser.add_argument("--every", type=int, default=1, help="Evaluate every n-th checkpoint (1: every iteration)")
    parser.add_argument("--test-config", default="configs/test.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Override test settings")
    parser.add_argument("--out", required=True, help="Output folder, e.g. results/long_02/learning_curve")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    test_cfg = apply_overrides(load_config(Path(args.test_config)), args.set)
    checkpoints = find_checkpoints(Path(args.checkpoints), set(args.job_ids) if args.job_ids else None, args.every,
                                   set(args.experiments) if args.experiments else None)
    if not checkpoints:
        sys.exit(f"No checkpoints found under {args.checkpoints}")
    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)

    todo = [c for c in checkpoints if not (out / "episodes" / f"{c['name']}.csv").is_file()]
    print(f"{len(checkpoints)} checkpoints, {len(checkpoints) - len(todo)} already evaluated, "
          f"{len(todo)} to evaluate with {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate_run, c, test_cfg, out / f"{c['name']}_steps.csv"): c for c in todo}
        for i, future in enumerate(as_completed(futures), 1):
            c = futures[future]
            steps_path = future.result()
            # Keep only the episode rewards; the per-step file would be large for this many checkpoints.
            steps = pd.read_csv(steps_path)
            steps.groupby("episode")["reward"].sum().rename("episode_reward").to_csv(
                out / "episodes" / f"{c['name']}.csv")
            steps_path.unlink()
            print(f"[{i}/{len(todo)}] {c['group']:>12}  seed {c['seed']}  step {c['step']:>9,}")

    # One row per checkpoint: its expected return (mean over the test episodes).
    rows = [{**{k: c[k] for k in ("group", "seed", "run", "step")},
             "mean_reward": pd.read_csv(out / "episodes" / f"{c['name']}.csv")["episode_reward"].mean()}
            for c in checkpoints]
    pd.DataFrame(rows).sort_values(["group", "seed", "step"]).to_csv(out / "checkpoints.csv", index=False)
    print(f"Results written to {out / 'checkpoints.csv'}")
