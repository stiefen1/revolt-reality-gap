"""Train a fresh adversary against one frozen, trained controller (the RARL paper's Fig. 4 test).

Each run found by scripts/evaluate_runs.py (PPO models and RARL protagonists) gets
its own new adversary, trained from scratch with the same force limits, budget,
hyperparameters and seed for every run, so all controllers face equally prepared
attackers. The controller is frozen and acts deterministically, as in testing.

Meant for a SLURM array with one task per run (SLURM_ARRAY_TASK_ID selects the
run); --index does the same locally. Select the runs with --experiments, --seeds and
--groups so that runs trained later cannot shift the task indices, and pass --expect
(the array size) so a task stops if the selection does not have that many runs.
Force limits come from the config's rl.rarl.force_limits (change them with --set).
Writes <out>/adversaries/<run>.zip and <run>.json. Evaluate afterwards with the same
selection and force limits:

    python scripts/evaluate_runs.py --out results/attack --adversaries results/attack/adversaries \
        --set "force_limits=[10,5,0]" <same --experiments/--seeds/--groups>

Usage (from the repository root):
    python scripts/train_attackers.py --list --experiments ppo_surge_sweep rarl_surge_sweep --groups PPO "RARL 10/5/0"
    python scripts/train_attackers.py --index 0 --experiments ...
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium")

import gymnasium as gym
from stable_baselines3 import PPO, SAC

from check_adversary import Deterministic
from evaluate_runs import find_runs
from src.rl.rarl.dynamics import TrajTrackingDynamics
from src.rl.rarl.rarl_env import AdversaryEnv
from src.utils.configs import apply_overrides, load_config

ALGORITHMS = {"PPO": PPO, "SAC": SAC}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="models")
    parser.add_argument("--job-ids", nargs="*", help="Only runs from these SLURM array job IDs")
    parser.add_argument("--experiments", nargs="*", help="Only runs with these experiment names")
    parser.add_argument("--seeds", nargs="*", type=int, help="Only runs with these seeds")
    parser.add_argument("--groups", nargs="*", help='Only runs with these group labels, e.g. PPO "RARL 10/5/0"')
    parser.add_argument("--expect", type=int, help="Stop unless exactly this many runs are selected")
    parser.add_argument("--config", default="configs/rarl/train_cluster.yaml",
                        help="Supplies env, adversary hyperparameters and force limits")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help='Override config settings, e.g. "rl.rarl.force_limits=[10,5,0]"')
    parser.add_argument("--timesteps", type=int, default=409_600, help="Adversary training steps per run")
    parser.add_argument("--seed", type=int, default=0, help="Adversary seed, the same for every run")
    parser.add_argument("--index", type=int, help="Run to attack (default: SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--out", default="results/attack")
    parser.add_argument("--list", action="store_true", help="Print the runs and their indices, then exit")
    args = parser.parse_args()

    runs = find_runs(Path(args.models), set(args.job_ids) if args.job_ids else None,
                     set(args.experiments) if args.experiments else None, set(args.seeds) if args.seeds else None,
                     set(args.groups) if args.groups else None)
    if args.expect is not None and len(runs) != args.expect:
        sys.exit(f"Expected {args.expect} runs, found {len(runs)} (use --list to see them)")
    if args.list:
        for i, run in enumerate(runs):
            print(f"{i:3d}  {run['group']:>12}  seed {run['seed']}  {run['run']}")
        sys.exit(0)
    index = args.index if args.index is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    if not 0 <= index < len(runs):
        sys.exit(f"Index {index} out of range: {len(runs)} runs found (use --list, and set the array size to match)")
    run = runs[index]

    cfg = apply_overrides(load_config(Path(args.config)), args.set)
    force_limits = [float(f) for f in cfg["rl"]["rarl"]["force_limits"]]
    adversary_cfg = cfg["rl"]["adversary"]
    print(f"Task {index}: attacking {run['group']} seed {run['seed']} ({run['run']})")
    print(f"Force limits [surge N, sway N, yaw Nm]: {force_limits}; adversary steps: {args.timesteps:,}")

    protagonist = ALGORITHMS[run["algorithm"]].load(run["model_path"], device="cpu")
    env = gym.wrappers.FlattenObservation(AdversaryEnv(
        TrajTrackingDynamics(cfg["env"], force_limits=force_limits), protagonist=Deterministic(protagonist)))
    adversary = ALGORITHMS[adversary_cfg["alg"]["name"]](
        adversary_cfg["policy"]["type"], env, policy_kwargs=adversary_cfg["policy"].get("kwargs", {}),
        device="cpu", verbose=1, **{"seed": args.seed, **adversary_cfg["alg"].get("hyperparams", {})})
    adversary.learn(total_timesteps=args.timesteps)

    out = Path(args.out) / "adversaries"
    out.mkdir(parents=True, exist_ok=True)
    adversary.save(out / run["run"])
    (out / f"{run['run']}.json").write_text(json.dumps({
        **run, "force_limits": force_limits, "adversary_timesteps": args.timesteps,
        "adversary_seed": args.seed, "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
    }, indent=2))
    print(f"Saved {out / run['run']}.zip")
