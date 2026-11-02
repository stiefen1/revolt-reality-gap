"""Plot TensorBoard training curves as PNG files, averaged over seeds.

Each run folder under the given experiment log directories is one seed. RARL
runs are grouped by force limit (read from models/RARL_<alg>/<run>/run_info.json) and
their protagonist and adversary are plotted separately. The line is the mean
over seeds and the band its 95% confidence interval (t-distribution).

Note: RARL training rewards are measured while the adversary pushes the vessel,
so they are not directly comparable with PPO; use scripts/evaluate_runs.py for that.

Usage:
    python scripts/plot_tensorboard.py tb_logs/ppo_screen_01 tb_logs/rarl_ppo_screen_01
    python scripts/plot_tensorboard.py tb_logs/ppo_screen_01 tb_logs/rarl_ppo_screen_01 \
        --tags rollout/ep_rew_mean train/value_loss train/approx_kl train/std
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import INK_SECONDARY, apply_style, group_color, group_label, order_groups


TAG_LABELS = {
    "rollout/ep_rew_mean": "Training episode reward",
    "rollout/ep_len_mean": "Training episode length",
    "train/value_loss": "Value loss",
    "train/approx_kl": "Approximate KL",
    "train/std": "Policy action std",
    "train/entropy_loss": "Entropy loss",
    "train/explained_variance": "Explained variance",
}


def find_series(log_dirs: list[Path], models_dir: Path, tags: list[str]) -> list[dict]:
    """One entry per (run, role) with the requested scalar tags."""
    series = []
    for log_dir in log_dirs:
        for event_dir in sorted({p.parent for p in log_dir.rglob("events.out.tfevents.*")}):
            role = "adversary" if event_dir.name.startswith("adversary") else "protagonist"
            run_name = event_dir.parent.name
            # models/RARL_PPO/<run>/ (or the older flat models/<run>/)
            info_path = next(models_dir.glob(f"**/{run_name}/run_info.json"), models_dir / run_name / "run_info.json")
            if info_path.is_file():  # RARL: <exp>/<run>/{protagonist,adversary}_1
                info = json.loads(info_path.read_text())
                group = group_label("RARL", info.get("force_limits"), info.get("adversary_prob"))
            elif event_dir.name.startswith(("protagonist", "adversary")):
                group = "RARL"
                print(f"Warning: {info_path} not found; {run_name} is plotted as plain 'RARL' "
                      "without its force level. Check --models.")
            else:  # PPO: <exp>/<experiment>__global=<seed>_1
                group = "PPO"
            # size_guidance=0 keeps every point instead of a subsample.
            acc = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
            acc.Reload()
            available = set(acc.Tags()["scalars"])
            data = {}
            for tag in tags:
                if tag in available:
                    events = acc.Scalars(tag)
                    steps = np.array([e.step for e in events])
                    values = np.array([e.value for e in events])
                    # One learn() call per RARL round writes its own file; keep the last value per step.
                    steps, index = np.unique(steps[::-1], return_index=True)
                    data[tag] = (steps, values[::-1][index])
            series.append({"group": group, "role": role, "path": event_dir, "data": data})
    return series


def mean_and_ci(curves: list[tuple[np.ndarray, np.ndarray]]):
    """Interpolate seeds onto a shared step grid and return mean and 95% CI."""
    start = max(c[0][0] for c in curves)
    stop = min(c[0][-1] for c in curves)
    grid = np.unique(np.concatenate([s[(s >= start) & (s <= stop)] for s, _ in curves]))
    values = np.vstack([np.interp(grid, s, v) for s, v in curves])
    mean = values.mean(axis=0)
    if len(curves) < 2:
        return grid, mean, mean, mean
    half = stats.t.ppf(0.975, len(curves) - 1) * values.std(axis=0, ddof=1) / np.sqrt(len(curves))
    return grid, mean, mean - half, mean + half


def plot_tag(series: list[dict], tag: str, role: str, path: Path) -> bool:
    selected = [s for s in series if s["role"] == role and tag in s["data"]]
    if not selected:
        return False
    fig, ax = plt.subplots(figsize=(10, 4.5))
    groups = order_groups(s["group"] for s in selected)
    curves = {g: [s["data"][tag] for s in selected if s["group"] == g] for g in groups}
    summaries = {g: mean_and_ci(c) for g, c in curves.items()}
    # Bands first so no band covers another group's line.
    for group, (steps, _, low, high) in summaries.items():
        ax.fill_between(steps, low, high, color=group_color(group), alpha=0.15, linewidth=0)
    for group, (steps, mean, _, _) in summaries.items():
        ax.plot(steps, mean, color=group_color(group), label=f"{group} (n={len(curves[group])})")
    ax.set_xlabel("Protagonist environment steps" if role == "protagonist" else "Adversary environment steps")
    ax.set_ylabel(TAG_LABELS.get(tag, tag))
    title = TAG_LABELS.get(tag, tag) + (" - RARL adversary" if role == "adversary" else "")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.ticklabel_format(axis="x", style="sci", scilimits=(3, 3))
    fig.text(0.01, 0.01, "Line: mean over seeds. Band: 95% confidence interval.",
             fontsize=8, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log_dirs", nargs="+", help="Experiment folders, e.g. tb_logs/ppo_screen_01")
    parser.add_argument("--models", default="models", help="Folder with RARL run_info.json files")
    parser.add_argument("--tags", nargs="+", default=["rollout/ep_rew_mean"])
    parser.add_argument("--out", default="plots/tensorboard")
    args = parser.parse_args()

    apply_style()
    series = find_series([Path(d) for d in args.log_dirs], Path(args.models), args.tags)
    if not series:
        sys.exit("No TensorBoard event files found")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for tag in args.tags:
        for role in ("protagonist", "adversary"):
            name = tag.replace("/", "_") + ("_adversary" if role == "adversary" else "")
            if plot_tag(series, tag, role, out / f"{name}.png"):
                print(f"Saved {out / name}.png")
