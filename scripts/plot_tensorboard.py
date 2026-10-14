"""Plot TensorBoard training curves, averaged over seeds, one PNG per tag.

Each run folder under the given log directories is one seed. RARL runs are
grouped by force limit (from models/RARL_<alg>/<run>/run_info.json); their
protagonist and adversary are plotted separately. Line: mean over seeds;
band: mean +/- 2 standard errors.

RARL training rewards are measured while the adversary pushes the vessel, so
they are not directly comparable with PPO; use scripts/evaluate_runs.py for that.

Usage:
    python scripts/plot_tensorboard.py tb_logs/ppo_long_02 tb_logs/rarl_ppo_long_02 --out plots/training
    python scripts/plot_tensorboard.py tb_logs/ppo_long_02 --tags rollout/ep_rew_mean train/value_loss
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import group_label, order_groups


def read_curve(event_dir: Path, tag: str):
    """Steps and values of one tag, or None if the run did not log it."""
    acc = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})  # 0 keeps every point.
    acc.Reload()
    if tag not in acc.Tags()["scalars"]:
        return None
    events = acc.Scalars(tag)
    # RARL writes one file per round; keep one value per step.
    steps, index = np.unique([e.step for e in events], return_index=True)
    return steps, np.array([e.value for e in events])[index]


def find_runs(log_dirs: list[str], models_dir: Path) -> list[dict]:
    """One entry per (run, role): which group it belongs to and where its logs are."""
    runs = []
    for log_dir in log_dirs:
        for event_dir in sorted({p.parent for p in Path(log_dir).rglob("events.out.tfevents.*")}):
            if event_dir.name.startswith(("protagonist", "adversary")):  # RARL: <exp>/<run>/<role>_<n>
                info = next(models_dir.glob(f"**/{event_dir.parent.name}/run_info.json"), None)
                force = json.loads(info.read_text())["force_limits"] if info else None
                role = "adversary" if event_dir.name.startswith("adversary") else "protagonist"
                runs.append({"group": group_label("RARL", force), "role": role, "dir": event_dir})
            else:  # PPO: <exp>/<experiment>__global=<seed>_1
                runs.append({"group": "PPO", "role": "protagonist", "dir": event_dir})
    return runs


parser = argparse.ArgumentParser()
parser.add_argument("log_dirs", nargs="+", help="Experiment folders, e.g. tb_logs/ppo_long_02")
parser.add_argument("--models", default="models", help="Folder with RARL run_info.json files")
parser.add_argument("--tags", nargs="+", default=["rollout/ep_rew_mean"])
parser.add_argument("--out", default="plots/training")
args = parser.parse_args()

runs = find_runs(args.log_dirs, Path(args.models))
if not runs:
    sys.exit("No TensorBoard event files found")
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

for tag in args.tags:
    for role in ("protagonist", "adversary"):
        selected = [r for r in runs if r["role"] == role]
        if not selected:
            continue
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for group in order_groups(r["group"] for r in selected):
            curves = [read_curve(r["dir"], tag) for r in selected if r["group"] == group]
            curves = [c for c in curves if c is not None]
            if not curves:
                continue
            # Put all seeds on the same steps, then take the mean and standard error.
            grid = np.linspace(max(s[0] for s, _ in curves), min(s[-1] for s, _ in curves), 500)
            values = np.array([np.interp(grid, s, v) for s, v in curves])
            mean = values.mean(axis=0)
            se = values.std(axis=0) / np.sqrt(len(curves))
            ax.plot(grid, mean, label=f"{group} (n={len(curves)})")
            ax.fill_between(grid, mean - 2 * se, mean + 2 * se, alpha=0.2)
        ax.set_title(f"{tag} ({role})")
        ax.set_xlabel("Environment steps")
        ax.set_ylabel(tag)
        ax.legend()
        fig.tight_layout()
        name = tag.replace("/", "_") + ("_adversary" if role == "adversary" else "")
        fig.savefig(out / f"{name}.png", dpi=150)
        plt.close(fig)
        print(f"Saved {out / name}.png")
