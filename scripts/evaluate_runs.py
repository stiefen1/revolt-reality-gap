"""Evaluate every trained run on the same fixed-seed test episodes.

Finds runs through their run_info.json, evaluates each final PPO model or RARL
protagonist in parallel without an adversary, and writes:

    <out>/steps/<run>.csv          reward per step (episode, seed, step, reward)
    <out>/episodes.csv             one row per episode with its episode reward
    <out>/summary_models.csv       one row per trained model
    <out>/summary_groups.csv       one row per method / force level
    <out>/eval_config.yaml         test settings used, for traceability

Test conditions come from --test-config; --set changes them, for example a
stronger current for a robustness test. Existing step CSVs are reused, so an
interrupted evaluation can be resumed by running the same command again.

Usage (from the repository root):
    python scripts/evaluate_runs.py --out results/nominal
    python scripts/evaluate_runs.py --out results/current_0.3 --set env.odm.current.speed.max=0.3
    python scripts/evaluate_runs.py --out results/attack --adversaries results/attack/adversaries

With --adversaries, each model is tested against its own adversary from
scripts/train_attackers.py (<dir>/<run>.zip), with the test config's force_limits.
"""

import argparse
import contextlib
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import trim_mean

# Allow running from the project root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import order_groups, run_label
from src.utils.configs import apply_overrides, load_config, load_model_config

CVAR_FRACTIONS = (0.1, 0.2)  # CVaR: mean episode reward of the worst 10% and 20% of episodes.
IQM_TRIM = 0.25              # IQM: mean after dropping the lowest and highest 25%.


def find_runs(models_dir: Path, job_ids: set[str] | None, experiments: set[str] | None = None,
              seeds: set[int] | None = None, groups: set[str] | None = None) -> list[dict]:
    """Return one entry per run folder that has a run_info.json and a final model.

    job_ids / experiments / seeds / groups: keep only runs from these SLURM array jobs /
    with these project.experiment_name values in their training config / with these
    seeds / with these group labels (e.g. "PPO", "RARL 10/5/0").
    """
    runs = []
    for info_path in sorted(models_dir.rglob("run_info.json")):
        info = json.loads(info_path.read_text())
        if job_ids and str(info.get("slurm_array_job_id")) not in job_ids:
            continue
        if seeds and info.get("seed") not in seeds:
            continue
        run_dir = info_path.parent
        model = resolve_model(run_dir)
        if model is None:
            print(f"Skipping {run_dir}: no final model yet")
            continue
        if experiments and model["config"].get("project", {}).get("experiment_name") not in experiments:
            continue
        group = run_label(model["method"], info)
        if groups and group not in groups:
            continue
        force = info.get("force_limits") if model["method"] == "RARL" else None
        runs.append({
            # models/RARL_PPO/<id> -> RARL_PPO_<id>; also unique for older flat folders.
            "run": "_".join(run_dir.relative_to(models_dir).parts),
            "group": group,
            "method": model["method"],
            "force_surge": float(force[0]) if force else 0.0,
            "seed": info.get("seed"),
            "algorithm": model["algorithm"],
            "model_path": str(model["model_path"]),
        })
    return runs


def resolve_model(path: Path) -> dict | None:
    """Final model of a run folder (RARL: protagonist.zip), or a model zip itself.

    Returns model_path, the training config, algorithm (PPO/SAC) and method (RARL or
    the algorithm); None if the folder has no model yet.
    """
    if path.is_file():
        model_path = path
    else:
        zips = [path / "protagonist.zip"] if (path / "protagonist.zip").is_file() else sorted(path.glob("*.zip"))
        if not zips:
            return None
        model_path = zips[0]
    config = load_model_config(model_path)
    rarl = "protagonist" in config["rl"]
    algorithm = config["rl"]["protagonist"]["alg"]["name"] if rarl else config["rl"]["alg"]["name"]
    return {"model_path": model_path, "config": config, "algorithm": algorithm,
            "method": "RARL" if rarl else algorithm}


def make_env(env_cfg: dict, adversary=None, force_limits=(0.0, 0.0, 0.0)):
    """The test env of every evaluation; returns (dynamics, flattened ProtagonistEnv)."""
    import gymnasium as gym

    from src.rl.rarl.dynamics import TrajTrackingDynamics
    from src.rl.rarl.rarl_env import ProtagonistEnv

    dynamics = TrajTrackingDynamics(env_cfg, force_limits=force_limits)
    return dynamics, gym.wrappers.FlattenObservation(ProtagonistEnv(dynamics, adversary=adversary))


def evaluate_run(run: dict, test_cfg: dict, steps_path: Path, adversary_path: str | None = None) -> Path:
    """Evaluate one model; runs in a worker process."""
    import warnings
    # Harmless float32 precision warnings from every worker's env would bury the progress lines.
    warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium")
    import torch
    from stable_baselines3 import PPO, SAC

    from src.rl.evaluation import SEED_OFFSET, evaluate

    torch.set_num_threads(1)  # One core per worker; parallelism comes from the pool.
    model = {"PPO": PPO, "SAC": SAC}[run["algorithm"]].load(run["model_path"], device="cpu")
    adversary = None
    force_limits = [0.0, 0.0, 0.0]
    if adversary_path:  # Attack test: the model's own adversary, acting on its most likely action.
        from check_adversary import Deterministic
        adversary = Deterministic(PPO.load(adversary_path, device="cpu"))
        force_limits = test_cfg["force_limits"]
    _, env = make_env(test_cfg["env"], adversary, force_limits)
    evaluation = test_cfg["evaluation"]
    tmp_path = steps_path.with_suffix(".partial")
    tmp_path.unlink(missing_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):  # evaluate() prints every episode.
        evaluate(model, env, tmp_path, evaluation["n_episodes"],
                 seed_offset=evaluation.get("seed_offset", SEED_OFFSET))
    tmp_path.rename(steps_path)
    return steps_path


def cvar(episode_rewards: pd.Series, fraction: float) -> float:
    """Conditional value at risk: mean of the worst `fraction` of episodes."""
    n = max(1, int(np.ceil(fraction * len(episode_rewards))))
    return float(np.sort(episode_rewards.to_numpy())[:n].mean())


def iqm(values, axis=None):
    """Interquartile mean: mean of the middle 50% of values."""
    return trim_mean(np.asarray(values, dtype=float), IQM_TRIM, axis=axis)


def bootstrap_ci(values: np.ndarray, statistic=np.mean, n_resamples: int = 10_000,
                 seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval of `statistic` over seeds (resampled with replacement)."""
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = statistic(rng.choice(values, size=(n_resamples, len(values))), axis=1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def cvar_name(fraction: float) -> str:
    return f"cvar{round(fraction * 100)}"


def summarize(episodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_model = (
        episodes.groupby(["group", "method", "force_surge", "seed", "run"])["episode_reward"]
        .agg(n_episodes="count", mean_reward="mean", std_reward="std", iqm_reward=iqm,
             **{cvar_name(f): partial(cvar, fraction=f) for f in CVAR_FRACTIONS},
             worst_episode="min")
        .reset_index()
    )
    rows = []
    for group, models in per_model.groupby("group"):
        means = models["mean_reward"].to_numpy()
        row = {"group": group, "n_seeds": len(models),
               "episodes_per_seed": int(models["n_episodes"].median())}
        # Average performance: mean over seeds of each model's mean episode reward.
        row["mean_reward"] = means.mean()
        row["mean_ci95_low"], row["mean_ci95_high"] = bootstrap_ci(means)
        # Robust average: IQM over seeds of each model's mean reward (Agarwal et al., 2021).
        row["iqm_reward"] = float(iqm(means))
        row["iqm_ci95_low"], row["iqm_ci95_high"] = bootstrap_ci(means, statistic=iqm)
        # Worst-case performance: mean over seeds of each model's CVaR (Pinto et al., 2017, Eq. 3).
        for f in CVAR_FRACTIONS:
            name, values = cvar_name(f), models[cvar_name(f)].to_numpy()
            row[name] = values.mean()
            row[f"{name}_ci95_low"], row[f"{name}_ci95_high"] = bootstrap_ci(values)
        # Spread between training seeds, and within a model across episodes.
        row["std_between_seeds"] = models["mean_reward"].std()
        row["std_within_model"] = models["std_reward"].mean()
        row["worst_seed_mean"] = models["mean_reward"].min()
        row["worst_episode"] = models["worst_episode"].min()
        rows.append(row)
    per_group = pd.DataFrame(rows).set_index("group").loc[order_groups([r["group"] for r in rows])].reset_index()
    return per_model, per_group


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="models", help="Folder searched for run_info.json")
    parser.add_argument("--test-config", default="configs/test.yaml",
                        help="Supplies env, evaluation.n_episodes and evaluation.seed_offset")
    parser.add_argument("--out", required=True, help="Output folder, e.g. results/nominal")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="Override test settings, e.g. env.odm.current.speed.max=0.3")
    parser.add_argument("--job-ids", nargs="*", help="Only runs from these SLURM array job IDs")
    parser.add_argument("--experiments", nargs="*",
                        help="Only runs with these experiment names (project.experiment_name), e.g. ppo_yaw_sweep")
    parser.add_argument("--seeds", nargs="*", type=int, help="Only runs with these seeds (run_info.json)")
    parser.add_argument("--groups", nargs="*", help='Only runs with these group labels, e.g. PPO "RARL 10/5/0"')
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--adversaries", help="Folder with one adversary per run (<run>.zip) from train_attackers.py")
    args = parser.parse_args()

    test_cfg = apply_overrides(load_config(Path(args.test_config)), args.set)
    runs = find_runs(Path(args.models), set(args.job_ids) if args.job_ids else None,
                     set(args.experiments) if args.experiments else None, set(args.seeds) if args.seeds else None,
                     set(args.groups) if args.groups else None)
    if not runs:
        sys.exit(f"No finished runs with run_info.json found under {args.models}")
    out = Path(args.out)
    (out / "steps").mkdir(parents=True, exist_ok=True)
    with (out / "eval_config.yaml").open("w") as f:
        yaml.safe_dump({"test_config": args.test_config, "overrides": args.set,
                        "adversaries": args.adversaries,
                        "adversary_force_limits": test_cfg.get("force_limits") if args.adversaries else None,
                        "evaluation": test_cfg["evaluation"], "env": test_cfg["env"]}, f, sort_keys=False)

    if args.adversaries:
        missing = [r["run"] for r in runs if not (Path(args.adversaries) / f"{r['run']}.zip").is_file()]
        if missing:
            sys.exit(f"No adversary in {args.adversaries} for {len(missing)} run(s), e.g. {missing[0]}.zip; "
                     "run scripts/train_attackers.py for them first")
    todo = [r for r in runs if not (out / "steps" / f"{r['run']}.csv").is_file()]
    print(f"{len(runs)} runs found, {len(runs) - len(todo)} already evaluated, "
          f"{len(todo)} to evaluate with {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate_run, r, test_cfg, out / "steps" / f"{r['run']}.csv",
                               str(Path(args.adversaries) / f"{r['run']}.zip") if args.adversaries else None): r
                   for r in todo}
        for i, future in enumerate(as_completed(futures), 1):
            run = futures[future]
            future.result()
            print(f"[{i}/{len(todo)}] {run['group']:>14}  seed {run['seed']}  {run['run']}")

    # One row per episode, then per-model and per-group summaries.
    frames = []
    for run in runs:
        steps = pd.read_csv(out / "steps" / f"{run['run']}.csv")
        episode = steps.groupby(["episode", "seed"]).agg(**{"episode_reward": ("reward", "sum"), "length": ("step", "max")})
        episode = episode.reset_index().rename(columns={"seed": "episode_seed"})
        frames.append(episode.assign(**{k: run[k] for k in ("group", "method", "force_surge", "seed", "run")}))
    episodes = pd.concat(frames, ignore_index=True)
    episodes.to_csv(out / "episodes.csv", index=False)
    per_model, per_group = summarize(episodes)
    per_model.to_csv(out / "summary_models.csv", index=False)
    per_group.to_csv(out / "summary_groups.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 1):
        print(per_group.to_string(index=False))
    print(f"\nResults written to {out}")
