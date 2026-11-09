"""Watch a trained controller drive one test episode, with the camera following the boat.

Runs the episode first (same env and seeds as scripts/evaluate_runs.py), then plays
it back: hull, thruster directions (length = propeller speed), path, trail, and the
adversary force when one is given.

Usage (from the repository root):
    python scripts/watch_episode.py models/PPO/<run>                  # episode 1
    python scripts/watch_episode.py models/RARL_PPO/<run> --episode 3 --speed 20
    python scripts/watch_episode.py models/PPO/<run> --set env.odm.current.speed.max=0.3
    python scripts/watch_episode.py models/PPO/<run> --save episode.mp4   # or .gif
    python scripts/watch_episode.py models/PPO/<run> --adversary results/attack/adversaries/<run>.zip
    python scripts/watch_episode.py models/RARL_PPO/<run> --adversary models/RARL_PPO/<run>/adversary.zip \
        --force-limits 10 5 0

As in evaluate_runs.py --adversaries, the adversary's force limits come from the test
config (force_limits, also via --set); --force-limits overrides them, e.g. to give a
RARL run's own adversary the limits it was trained with.
"""

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from python_vehicle_simulator.utils.math_fn import Rzyx
from stable_baselines3 import PPO, SAC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_runs import make_env, resolve_model
from plot_style import INK, INK_MUTED, INK_SECONDARY, SURFACE, apply_style, group_color, run_label
from src.rl.evaluation import SEED_OFFSET, episode_seed
from src.utils.configs import apply_overrides, load_config

warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium")
VIEW = 15.0  # Half-width of the view around the boat [m].
ADVERSARY_COLOR = "#c4314b"
MAX_FPS = 30  # Saved videos skip frames above this; GIF viewers slow down shorter frames.


def run_info(path: Path) -> dict:
    """Run info of a model or adversary zip: the <run>.json that scripts/train_attackers.py
    writes next to an attacker, else the run_info.json of its run (also from round_NNN/)."""
    for candidate in (path.with_suffix(".json"), path.parent / "run_info.json", path.parent.parent / "run_info.json"):
        if candidate.is_file():
            return json.loads(candidate.read_text())
    return {}


def run_name(model_path: Path) -> str:
    """Run name as in evaluate_runs.py (<method>_<run>), plus the round of a RARL round model."""
    run_dir = model_path.parent
    if not (run_dir / "run_info.json").is_file() and (run_dir.parent / "run_info.json").is_file():
        return f"{run_dir.parent.parent.name}_{run_dir.parent.name} {run_dir.name}"
    return f"{run_dir.parent.name}_{run_dir.name}"


def run_episode(model, env_cfg: dict, seed: int, adversary=None, force_limits=(0.0, 0.0, 0.0)) -> dict:
    """Play one episode and record what is needed to draw every step."""
    dynamics, env = make_env(env_cfg, adversary, force_limits)

    def snapshot(total: float) -> dict:
        # The force is the one applied during the step that led to this state.
        return {
            "states": dynamics.own_vessel.states.copy(),
            "hull": np.array(dynamics.own_vessel.geometry_for_2D_plot),  # (East, North)
            "force": np.zeros(3) if dynamics.external_force is None else dynamics.external_force.copy(),
            "targets": np.array(dynamics.get_target_wpts())[:, 0:2],
            "V_des": dynamics.V_des[0],
            "wind": dynamics.wind.norm,
            "current": dynamics.current.norm,
            "return": total,
        }

    obs, _ = env.reset(seed=seed)
    total, done = 0.0, False
    frames = [snapshot(total)]
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        done = terminated or truncated
        frames.append(snapshot(total))
    path = np.array(dynamics.path.waypoints)
    step_time = dynamics.dt * dynamics.action_repeat
    xy = dynamics.actuators_params.xy[:dynamics.n_active_thrusters]
    speed_max = dynamics.actuators_params.speed_max[:dynamics.n_active_thrusters]
    env.close()
    return {"frames": frames, "path": path, "step_time": step_time, "thruster_xy": xy,
            "speed_max": speed_max, "return": total}


def body_to_ne(states: np.ndarray, body_xy: np.ndarray) -> np.ndarray:
    """Body-frame points (x forward, y starboard) to (North, East), as TrajTrackingDynamics.render."""
    return body_xy @ Rzyx(*states[3:6])[0:2, 0:2].T + states[0:2]


def animate(ep: dict, title: str, color: str, speed: float, save: str | None) -> None:
    apply_style()
    frames, path = ep["frames"], ep["path"]
    trail = np.array([f["states"][0:2] for f in frames])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.grid(True, axis="both")  # A map: grid both ways, not only the y grid of the plot style.
    ax.plot(path[:, 1], path[:, 0], "--", color=INK_MUTED, lw=1, label="path")
    trail_line, = ax.plot([], [], color=color, lw=1, label="trail")
    hull_patch, = ax.fill([], [], fc=color, ec=INK, lw=1)
    thruster_lines = [ax.plot([], [], color=INK_SECONDARY, lw=2.5)[0] for _ in ep["thruster_xy"]]
    targets_plot = ax.scatter([], [], color=INK, s=20, label="targets")
    force_arrow = ax.quiver([0], [0], [0], [0], color=ADVERSARY_COLOR, angles="xy", scale_units="xy", scale=1,
                            width=0.006)
    text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", family="monospace", fontsize=9,
                   bbox=dict(facecolor=SURFACE, edgecolor=INK_MUTED, alpha=0.85))
    ax.set_aspect("equal")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title(title, fontsize=10)
    ax.plot([], [], color=INK_SECONDARY, lw=2.5, label="thrust (length = rpm)")
    ax.legend(loc="lower right", fontsize=8)

    def draw(k: int):
        f = frames[k]
        s = f["states"]
        N, E = s[0], s[1]
        hull_patch.set_xy(f["hull"].T)
        trail_line.set_data(trail[:k + 1, 1], trail[:k + 1, 0])
        for i, line in enumerate(thruster_lines):
            # Thrust points along the azimuth angle in the body frame; drawn behind the thruster.
            alpha, n = s[12 + i], s[15 + i]
            length = 2.0 * n / ep["speed_max"][i]
            start = ep["thruster_xy"][i]
            end = start - length * np.array([np.cos(alpha), np.sin(alpha)])
            ne = body_to_ne(s, np.array([start, end]))
            line.set_data(ne[:, 1], ne[:, 0])
        targets_plot.set_offsets(f["targets"][:, ::-1])
        # Adversary force (body frame, N) as an arrow from the boat, 0.2 m per N.
        force_ne = body_to_ne(s, np.array([[0.0, 0.0], 0.2 * f["force"][0:2]])) - s[0:2]
        force_arrow.set_offsets([E, N])
        force_arrow.set_UVC(force_ne[1, 1], force_ne[1, 0])
        u, v, r = s[6], s[7], s[11]
        drift = np.rad2deg(np.arctan2(v, u)) if np.hypot(u, v) > 0.05 else 0.0
        text.set_text(
            f"t = {k * ep['step_time']:5.0f} s   return = {f['return']:6.0f}\n"
            f"U = {np.hypot(u, v):.2f} m/s (V_des {f['V_des']:.2f})\n"
            f"u = {u:+.2f}  v = {v:+.2f}  drift = {drift:+4.0f} deg\n"
            f"r = {np.rad2deg(r):+5.1f} deg/s\n"
            f"wind {f['wind']:.1f} m/s   current {f['current']:.2f} m/s\n"
            f"adv. force {f['force'][0]:+5.1f} N {f['force'][1]:+5.1f} N {f['force'][2]:+5.1f} Nm"
        )
        ax.set_xlim(E - VIEW, E + VIEW)
        ax.set_ylim(N - VIEW, N + VIEW)
        return []

    # Show every stride-th step so the frame rate stays at most MAX_FPS.
    stride = math.ceil(speed / ep["step_time"] / MAX_FPS)
    fps = speed / (ep["step_time"] * stride)
    shown = list(range(0, len(frames), stride))
    if shown[-1] != len(frames) - 1:
        shown.append(len(frames) - 1)
    anim = FuncAnimation(fig, draw, frames=shown, interval=1000 / fps, repeat=False)
    if save:
        anim.save(save, fps=fps, dpi=100)
        print(f"Saved {save}")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="model zip or run folder")
    parser.add_argument("--episode", type=int, default=1, help="test episode number, as in episodes.csv")
    parser.add_argument("--test-config", default="configs/test.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. env.odm.wind.speed.max=10")
    parser.add_argument("--adversary", type=Path,
                        help="adversary zip, e.g. from train_attackers.py or a RARL run's adversary.zip")
    parser.add_argument("--force-limits", type=float, nargs=3,
                        help="adversary force limits [surge N, sway N, yaw Nm] (default: the test config's)")
    parser.add_argument("--speed", type=float, default=10.0, help="playback speed relative to real time")
    parser.add_argument("--save", help="write a video (.mp4 needs ffmpeg, or .gif) instead of showing it")
    args = parser.parse_args()
    if args.force_limits and not args.adversary:
        parser.error("--force-limits needs --adversary (without one no force is applied)")

    if args.save:
        plt.switch_backend("Agg")
    test_cfg = apply_overrides(load_config(Path(args.test_config)), args.set)
    resolved = resolve_model(args.model)
    if resolved is None:
        sys.exit(f"No model zip in {args.model} (no final model yet?)")
    model_path = resolved["model_path"]
    model = {"PPO": PPO, "SAC": SAC}[resolved["algorithm"]].load(model_path, device="cpu")
    group = run_label(resolved["method"], run_info(model_path))

    adversary, force_limits = None, [0.0, 0.0, 0.0]
    if args.adversary:
        from check_adversary import Deterministic
        adversary = Deterministic(PPO.load(args.adversary, device="cpu"))
        force_limits = args.force_limits or test_cfg["force_limits"]
        print(f"Adversary force limits: {force_limits}")
        # The adversary's actions are fractions of its limits, so other limits change its forces.
        trained = run_info(args.adversary).get("force_limits")
        if trained and list(map(float, trained)) != list(map(float, force_limits)):
            print(f"Note: the adversary was trained with force limits {trained}")

    seed = episode_seed(args.episode, test_cfg["evaluation"].get("seed_offset", SEED_OFFSET))
    ep = run_episode(model, test_cfg["env"], seed, adversary, force_limits)
    print(f"Episode {args.episode} (seed {seed}): return {ep['return']:.1f}")
    title = f"{group}  {run_name(model_path)}\nepisode {args.episode}" + (" vs adversary" if adversary else "")
    animate(ep, title, group_color(group), args.speed, args.save)
