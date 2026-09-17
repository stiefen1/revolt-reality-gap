"""Generate (and optionally submit) a SLURM batch script from a config file.

All job parameters come from the config's ``hpc`` section — nothing is
hardcoded here. Use a different config file for training vs. tuning vs. testing.

Usage
-----
    python scripts/launch_slurm.py --config configs/train.yaml --dry-run
    python scripts/launch_slurm.py --config configs/train.yaml --submit
    python scripts/launch_slurm.py --config configs/tune.yaml  --submit
"""

import argparse, datetime, json, re, subprocess, sys
from itertools import product as cartesian
from pathlib import Path

# Allow running from the project root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rl.configs import TrainCfg


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_combinations(params: dict, mode: str = "grid", n_samples: int = 0, seed: int = 0) -> list[dict]:
    """Parameter combinations for an array job.

    mode="grid":   cartesian product of the lists (default, as before).
    mode="random": n_samples draws. Each param is either a list (pick one uniformly) or a dict
                   {min, max, log: bool, int: bool} (draw uniformly, optionally log-uniform / integer).
                   Random search covers a space with far fewer runs than a grid when only a few
                   parameters matter (Bergstra & Bengio, 2012).
    """
    if not params:
        return []
    keys = list(params.keys())
    if mode == "grid":
        values = [v if isinstance(v, list) else [v] for v in params.values()]
        return [dict(zip(keys, combo)) for combo in cartesian(*values)]
    if mode != "random":
        raise ValueError(f"hpc.array.mode must be 'grid' or 'random', got {mode!r}")
    import math, random
    rng = random.Random(seed)
    combos = []
    for _ in range(int(n_samples)):
        c = {}
        for k, spec in params.items():
            if isinstance(spec, list):
                c[k] = rng.choice(spec)
            elif isinstance(spec, dict) and "min" in spec and "max" in spec:
                lo, hi = float(spec["min"]), float(spec["max"])
                if spec.get("log"):
                    v = math.exp(rng.uniform(math.log(lo), math.log(hi)))
                else:
                    v = rng.uniform(lo, hi)
                c[k] = int(round(v)) if spec.get("int") else round(v, 6)
            else:
                c[k] = spec
        combos.append(c)
    return combos


def _resolve_refs(text: str, cfg: dict) -> str:
    """Replace ``${section.key}`` placeholders with values from *cfg*."""

    def _get(node: dict, keys: list[str]):
        for k in keys:
            node = node[k]
        return node

    def _replacer(match: re.Match) -> str:
        path = match.group(1).split(".")
        try:
            return str(_get(cfg, path))
        except (KeyError, TypeError):
            return match.group(0)  # leave unresolved refs intact

    return re.sub(r"\$\{([^}]+)\}", _replacer, text)


# ---------------------------------------------------------------------------
# Script generation
# ---------------------------------------------------------------------------

def make_sweep_dir(cfg: dict, root: str = "sweeps") -> Path:
    """One folder per submission: <root>/<job_name>_<timestamp>/ holds the script, combinations, config and logs.

    Each array task reads combinations.json from *its own* sweep folder, so submitting a new sweep can never
    change the parameters of tasks still waiting in the queue.
    """
    job_name = cfg["hpc"].get("slurm_script", {}).get("job_name", "job")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    d = Path(root) / f"{job_name}_{stamp}"
    d.mkdir(parents=True, exist_ok=False)
    (d / "logs").mkdir()
    return d


def build_slurm_script(cfg: dict, sweep_dir: Path | None = None) -> str:
    hpc = cfg["hpc"]
    slurm_cfg = hpc.get("slurm_script", {})
    env_cfg = hpc.get("environment", {})
    array_cfg = hpc.get("array", {})

    output_dir = str(sweep_dir / "logs") if sweep_dir else slurm_cfg.get("output_dir", "slurm_files/").rstrip("/")
    job_name = slurm_cfg.get("job_name", "job")
    is_array = array_cfg.get("enabled", False)
    array_params = array_cfg.get("params", {})
    combos = compute_combinations(array_params, array_cfg.get("mode", "grid"), array_cfg.get("n_samples", 0),
                                  array_cfg.get("seed", 0)) if is_array else []
    array_size = len(combos) if combos else array_cfg.get("size", 1)
    log_suffix = "%A_%a" if is_array else "%j"

    lines: list[str] = ["#!/bin/bash", ""]

    # ---- SBATCH directives ------------------------------------------------
    if is_array:
        lines.append(f"#SBATCH --array=0-{array_size - 1}")

    lines += [
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --partition={hpc['partition']}",
        f"#SBATCH --time={hpc['time']}",
        f"#SBATCH --nodes={hpc['nodes']}",
        f"#SBATCH --ntasks={hpc['ntasks']}",
        f"#SBATCH --cpus-per-task={hpc['cpus_per_task']}",
        f"#SBATCH --gpus={hpc['gpus']}",
        f"#SBATCH --mem={hpc['mem']}",
        f"#SBATCH --output={output_dir}/{log_suffix}.out",
        f"#SBATCH --error={output_dir}/{log_suffix}.err",
    ]

    # Optional: which allocation to charge and which QOS (e.g. account: share-ie-idi, qos: high for more GPUs per user)
    if hpc.get("account"):
        lines.append(f"#SBATCH --account={hpc['account']}")
    if hpc.get("qos"):
        lines.append(f"#SBATCH --qos={hpc['qos']}")
    for extra in slurm_cfg.get("extra_sbatch_args", []):
        lines.append(f"#SBATCH {extra}")

    lines.append("")

    # ---- Environment setup -----------------------------------------------
    modules = env_cfg.get("modules", [])
    if modules:
        lines.append("# Load modules")
        lines.append("module purge")
        for mod in modules:
            lines.append(f"module load {mod}")
        lines.append("")

    conda_env = env_cfg.get("conda_env")
    if conda_env:
        lines += [
            "# Activate conda environment",
            'eval "$(conda shell.bash hook)"',
            f"conda activate {conda_env}",
            "",
        ]

    # ---- Diagnostics (logged to .out before training starts) -------------
    lines += [
        "# Diagnostics",
        "echo '=== nvidia-smi ==='",
        "nvidia-smi",
        "echo '=== Python/PyTorch ==='",
        "python -c \"import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda)\"",
        "",
    ]

    # ---- Launch command ---------------------------------------------------
    raw_command = hpc["launcher"]["command"].strip()
    launch_command = _resolve_refs(raw_command, cfg)
    if sweep_dir:
        lines += [f"export SWEEP_DIR={sweep_dir.resolve()}", ""]
        if combos:
            launch_command += f" --combinations {(sweep_dir / 'combinations.json').resolve()}"
    elif combos:
        combos_path = Path(output_dir) / "combinations.json"
        launch_command += f" --combinations {combos_path}"
    lines += ["# Launch", launch_command, ""]

    # ---- Optional evaluation right after training (same allocation, no display) -----------------------
    post = hpc.get("post_eval", {})
    if post.get("enabled") and sweep_dir:
        suites = post.get("suites", ["selection"])
        episodes = post.get("episodes")
        ep_flag = f" --episodes {episodes}" if episodes else ""
        lines += [
            "# Evaluate the model this task just trained (found through its manifest)",
            f'MODEL=$(python -m scripts.find_model --sweep-dir "$SWEEP_DIR" --task "${{SLURM_ARRAY_TASK_ID:-}}")',
            'if [ -n "$MODEL" ]; then',
        ]
        for suite in suites:
            lines.append(f'  python -m scripts.evaluate --model "$MODEL" --suite {suite}{ep_flag}')
        lines += ["else", '  echo "post_eval: no completed model found for this task" >&2', "fi", ""]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate (and optionally submit) a SLURM job script from a config file."
    )
    parser.add_argument(
        "-c", "--config",
        type=Path,
        default=Path("configs/train.yaml"),
        help="Path to the training config (default: configs/train.yaml).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination path for the generated .slurm file. "
             "Defaults to <output_dir>/<job_name>.slurm as defined in the config.",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit the generated script immediately via sbatch.",
    )
    parser.add_argument(
        "--sweeps-root",
        type=str,
        default="sweeps",
        help="Parent folder for per-submission sweep folders (default: sweeps/).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generated script to stdout without writing or submitting.",
    )
    args = parser.parse_args()

    cfg = TrainCfg.from_yaml(args.config).as_dict()

    if args.dry_run:
        # Preview with a placeholder sweep folder so the printed script matches what --submit generates
        preview_dir = Path(args.sweeps_root) / f"{cfg['hpc'].get('slurm_script', {}).get('job_name', 'job')}_<timestamp>"
        print(build_slurm_script(cfg, sweep_dir=preview_dir))
        return

    # One folder per submission (see make_sweep_dir)
    sweep_dir = make_sweep_dir(cfg, root=args.sweeps_root)
    script = build_slurm_script(cfg, sweep_dir=sweep_dir)
    slurm_cfg = cfg["hpc"].get("slurm_script", {})

    output_path = args.output or sweep_dir / f"{slurm_cfg.get('job_name', 'train')}.slurm"
    output_path.write_text(script, encoding="utf-8")
    print(f"Sweep folder: {sweep_dir}\nScript written to: {output_path}")

    # Combinations + resolved config + provenance, needed at job runtime and by the registry
    array_cfg = cfg["hpc"].get("array", {})
    combos = compute_combinations(array_cfg["params"], array_cfg.get("mode", "grid"), array_cfg.get("n_samples", 0),
                                  array_cfg.get("seed", 0)) if array_cfg.get("enabled") and array_cfg.get("params") else []
    if combos:
        (sweep_dir / "combinations.json").write_text(json.dumps(combos, indent=2))
        print(f"Combinations ({len(combos)} total) written to: {sweep_dir / 'combinations.json'}")
    import yaml
    from src.utils.provenance import git_info
    (sweep_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (sweep_dir / "sweep.json").write_text(json.dumps({
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": str(Path(args.config).resolve()),
        "job_name": slurm_cfg.get("job_name"),
        "n_tasks": len(combos) or 1,
        "sweep_params": array_cfg.get("params", {}),
        "git": git_info(Path(__file__).resolve().parents[1]),
    }, indent=2))

    if args.submit and not (cfg.get("experiment") or {}).get("hypothesis"):
        print("WARNING: config has no experiment.hypothesis — add an 'experiment:' block (id, hypothesis) and the "
              "matching E-note in Obsidian before submitting.", file=sys.stderr)
    if args.submit:
        result = subprocess.run(
            ["sbatch", str(output_path)],
            capture_output=True,
            text=True,
        )
        if result.stdout:
            print(result.stdout.strip())
        if result.returncode != 0:
            print(result.stderr.strip(), file=sys.stderr)
            sys.exit(result.returncode)
        m = re.search(r"Submitted batch job (\d+)", result.stdout or "")
        if m:
            meta = json.loads((sweep_dir / "sweep.json").read_text())
            meta["slurm_job_id"] = m.group(1)
            tmp = sweep_dir / "sweep.json.tmp"; tmp.write_text(json.dumps(meta, indent=2)); tmp.replace(sweep_dir / "sweep.json")


if __name__ == "__main__":
    main()
