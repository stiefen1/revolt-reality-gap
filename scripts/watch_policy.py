"""
Watch a trained policy in a live dashboard: follow-cam map with trail, thrust vectors and target
waypoints, plus time series of tracking error, speed, reward and actions.

Usage:
    python -m scripts.watch_policy                                  # newest model in models/
    python -m scripts.watch_policy --model checkpoints/SAC/<run>/demo_local_50000_steps.zip
    python -m scripts.watch_policy --zoom 8 --episodes 1
    python -m scripts.watch_policy --save runs/demo.gif --steps 300 --every 3
"""

import argparse, glob, os
from pathlib import Path
from typing import Optional

import numpy as np


def find_model(model: Optional[str]) -> str:
    if model is not None:
        return model
    candidates = glob.glob("models/*/*/*.zip")
    if not candidates:
        raise FileNotFoundError("No trained model found in models/. Train one first or pass --model.")
    return max(candidates, key=os.path.getmtime)


def find_cfg(model_path: str) -> str:
    """Final models store <name>.yaml next to <name>.zip; checkpoints store one yaml per run folder."""
    same_name = Path(model_path).with_suffix(".yaml")
    if same_name.exists():
        return str(same_name)
    yamls = sorted(Path(model_path).parent.glob("*.yaml"))
    if not yamls:
        raise FileNotFoundError(f"No config (.yaml) found next to {model_path}")
    return str(yamls[0])


def body_to_ne(north: float, east: float, psi: float, x: np.ndarray, y: np.ndarray):
    """Rotate body-frame points (x forward, y starboard) into (north, east)."""
    c, s = np.cos(psi), np.sin(psi)
    return north + c * x - s * y, east + s * x + c * y


def main() -> None:
    parser = argparse.ArgumentParser(description="Live dashboard for a trained ReVolt policy.")
    parser.add_argument("--model", type=str, default=None, help="Path to .zip (default: newest in models/)")
    parser.add_argument("--config", type=str, default=None, help="Env config to run in (default: the yaml saved next to the model)")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps", type=int, default=None, help="Stop after this many steps in total")
    parser.add_argument("--zoom", type=float, default=12.0, help="Half-width of the map view in metres")
    parser.add_argument("--every", type=int, default=1, help="Redraw every N steps (higher = faster)")
    parser.add_argument("--seed", type=int, default=None, help="Seed the first reset")
    parser.add_argument("--save", type=str, default=None, help="Save frames as a GIF instead of showing a window")
    parser.add_argument("--no-fields", action="store_true", help="Hide the wind/current arrow fields on the map")
    args = parser.parse_args()

    if args.save:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import gymnasium as gym
    from stable_baselines3 import SAC, PPO
    from src.rl.env import TrajTrackingEnv
    from src.rl.configs import EnvCfg

    model_path = find_model(args.model)
    cfg_path = args.config or find_cfg(model_path)
    cfg = EnvCfg.from_yaml(cfg_path).as_dict()
    try:
        model = SAC.load(model_path)
    except Exception:
        model = PPO.load(model_path)
    from src.rl.history import make_flat_env, history_length_of_model
    base = make_flat_env(cfg, history_length=1)
    k = history_length_of_model(model, base.observation_space.shape[0]); base.close()
    env = make_flat_env(cfg, history_length=k)       # same observation stack the model was trained on
    e = env.unwrapped
    print(f"Model:  {model_path}\nConfig: {cfg_path}")

    params = e.actuators_params
    n_thr = e.n_active_thrusters
    thr_names = ["port aft", "starboard aft", "bow"][:n_thr]
    thr_short = ["port", "stbd", "bow"][:n_thr]
    f_max = float(np.max(params.f_max[:n_thr]))
    reward_max = e.reward_params["mu_path"] * (1 + e.reward_params["mu_speed"] * (1 + e.reward_params["mu_power"]))

    # ----- figure layout -----
    C = dict(path="#9aa5ad", trail="#1c5b85", hull="#12212e", hull_fill="#d6e4ee", target="#c4571a",
             thrust=["#2e7a5c", "#8e44ad", "#b07a16"], wind="#b03a2e", current="#1c5b85", ref="#c4571a")
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.35, 1], hspace=0.75, wspace=0.18, left=0.05, right=0.98, top=0.9, bottom=0.07)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_d, ax_v, ax_r, ax_a = (fig.add_subplot(gs[i, 1]) for i in range(4))
    for ax in (ax_v, ax_r, ax_a):
        ax.sharex(ax_d)

    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("East [m]"); ax_map.set_ylabel("North [m]")
    ax_map.grid(alpha=0.25)
    path_line, = ax_map.plot([], [], "--", color=C["path"], lw=1.5, label="reference path")
    trail_line, = ax_map.plot([], [], color=C["trail"], lw=2, alpha=0.7, label="travelled")
    hull_patch = plt.Polygon(np.zeros((3, 2)), closed=True, fc=C["hull_fill"], ec=C["hull"], lw=1.5, zorder=5)
    ax_map.add_patch(hull_patch)
    target_pts = ax_map.scatter([], [], s=60, marker="D", color=C["target"], zorder=6, label="target waypoints")
    thrust_lines = [ax_map.plot([], [], color=C["thrust"][i], lw=3, solid_capstyle="round", zorder=7,
                                label=f"thrust {thr_names[i]}")[0] for i in range(n_thr)]
    ax_map.legend(loc="upper left", fontsize=8, framealpha=0.9)
    info_box = ax_map.text(0.99, 0.01, "", transform=ax_map.transAxes, ha="right", va="bottom", family="monospace",
                           fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#b9c7d0", alpha=0.95), zorder=10)

    # wind/current compass in the top-right corner of the map
    ax_comp = ax_map.inset_axes([0.78, 0.74, 0.21, 0.25])
    ax_comp.set_xlim(-1.3, 1.3); ax_comp.set_ylim(-1.3, 1.3); ax_comp.set_aspect("equal")
    ax_comp.set_xticks([]); ax_comp.set_yticks([])
    ax_comp.add_patch(plt.Circle((0, 0), 1.0, fill=False, ec="#b9c7d0"))
    ax_comp.text(0, 1.12, "N", ha="center", va="center", fontsize=8, color="#6b8095")
    wind_q = ax_comp.quiver([0], [0], [0], [0], color=C["wind"], angles="xy", scale_units="xy", scale=1, width=0.035)
    cur_q = ax_comp.quiver([0], [0], [0], [0], color=C["current"], angles="xy", scale_units="xy", scale=1, width=0.035)
    comp_text = ax_comp.text(0, -1.25, "", ha="center", va="top", fontsize=7.5)

    # wind and current as arrow fields over the map (uniform in the model, so the grid shows direction/strength)
    field_n = 9
    grid = np.linspace(-1, 1, field_n)
    GX, GY = np.meshgrid(grid, grid)
    cur_field = ax_map.quiver(GX, GY, GX * 0, GY * 0, color=C["current"], alpha=0.35, angles="xy", scale_units="xy",
                              scale=1, width=0.003, zorder=1, label="current field")
    wind_field = ax_map.quiver(GX[::2, ::2], GY[::2, ::2], GX[::2, ::2] * 0, GY[::2, ::2] * 0, color=C["wind"], alpha=0.35,
                               angles="xy", scale_units="xy", scale=1, width=0.004, zorder=1, label="wind field")
    if args.no_fields:
        cur_field.set_visible(False); wind_field.set_visible(False)
    else:
        ax_map.legend(loc="upper left", fontsize=8, framealpha=0.9)   # rebuild so the two fields appear in the legend

    def series(ax, title, ylabel):
        ax.set_title(title, loc="left"); ax.set_ylabel(ylabel); ax.grid(alpha=0.25)
    series(ax_d, "Distance to path", "m")
    series(ax_v, "Speed vs. target speed", "m/s")
    series(ax_r, f"Reward per step (max {reward_max:.0f})", "")
    series(ax_a, "", "action [-1, 1]")
    ax_a.set_xlabel("time [s]")
    d_line, = ax_d.plot([], [], color=C["trail"], lw=1.5)
    v_line, = ax_v.plot([], [], color=C["trail"], lw=1.5, label="speed V")
    vdes_line, = ax_v.plot([], [], "--", color=C["ref"], lw=1.5, label="target V_des")
    ax_v.legend(loc="lower right", fontsize=7.5)
    r_line, = ax_r.plot([], [], color=C["trail"], lw=1.5)
    ax_r.set_ylim(0, reward_max * 1.05)
    act_labels = [f"angle {n}" for n in thr_short] + [f"prop speed {n}" for n in thr_short]
    act_styles = ["-"] * n_thr + ["--"] * n_thr
    act_lines = [ax_a.plot([], [], act_styles[i], color=C["thrust"][i % n_thr], lw=1.2, label=act_labels[i])[0]
                 for i in range(2 * n_thr)]
    ax_a.set_ylim(-1.1, 1.1)
    ax_a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2 * n_thr, fontsize=7.5, frameon=False,
                title="Policy actions", title_fontsize=9, alignment="left")

    frames = []
    total_steps = 0
    plt.ion()
    if not args.save:
        plt.show()

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed if ep == 0 else None)
        wp = np.asarray(e.path.waypoints)
        path_line.set_data(wp[:, 1], wp[:, 0])
        hist = {k: [] for k in ("t", "n", "e", "d", "v", "vdes", "r", "a")}
        ep_return = 0.0

        for step in range(e.max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            s = e.own_vessel.states
            ep_return += reward
            hist["t"].append(e._step * e.action_repeat * e.dt)
            hist["n"].append(s[0]); hist["e"].append(s[1])
            hist["d"].append(e.dist_to_target()); hist["v"].append(np.hypot(s[6], s[7]))
            hist["vdes"].append(e.V_des[0]); hist["r"].append(reward); hist["a"].append(np.asarray(action).copy())
            total_steps += 1
            done = terminated or truncated or (args.steps is not None and total_steps >= args.steps)

            if step % args.every == 0 or done:
                north, east, psi = s[0], s[1], s[5]
                gx, gy = e.own_vessel.geometry_for_2D_plot
                hull_patch.set_xy(np.column_stack([gx, gy]))
                trail_line.set_data(hist["e"], hist["n"])
                targets = np.asarray(e.get_target_wpts())
                target_pts.set_offsets(np.column_stack([targets[:, 1], targets[:, 0]]))

                for i in range(n_thr):
                    alpha, speed = s[12 + i], s[15 + i]
                    thrust = params.k_pos[i] * speed * abs(speed)
                    length = 4.0 * thrust / f_max  # 4 m arrow = full thrust
                    bx, by = params.xy[i]
                    n0, e0 = body_to_ne(north, east, psi, np.array([bx]), np.array([by]))
                    n1, e1 = body_to_ne(north, east, psi, np.array([bx + length * np.cos(alpha)]),
                                        np.array([by + length * np.sin(alpha)]))
                    thrust_lines[i].set_data([e0[0], e1[0]], [n0[0], n1[0]])

                ax_map.set_xlim(east - args.zoom, east + args.zoom)
                ax_map.set_ylim(north - args.zoom, north + args.zoom)
                info_box.set_text(
                    f"t      {hist['t'][-1]:6.0f} s\n"
                    f"V      {hist['v'][-1]:6.2f} m/s\n"
                    f"V_des  {hist['vdes'][-1]:6.2f} m/s\n"
                    f"offset {hist['d'][-1]:6.2f} m\n"
                    f"reward {ep_return:6.0f}"
                )

                for q, field in ((wind_q, e.wind), (cur_q, e.current)):
                    norm_ref = max(field.norm, 1e-9)
                    q.set_UVC([field.v_east / norm_ref], [field.v_north / norm_ref])
                if not args.no_fields:
                    span = 2 * args.zoom
                    cell = span / (field_n - 1)
                    for q, field, ref, step in ((cur_field, e.current, 0.3, 1), (wind_field, e.wind, 12.0, 2)):
                        gx = east - args.zoom + (GX[::step, ::step] + 1) / 2 * span
                        gy = north - args.zoom + (GY[::step, ::step] + 1) / 2 * span
                        L = cell * step * (0.15 + 0.6 * min(1.0, field.norm / ref))   # arrow length in metres
                        d = np.hypot(field.v_east, field.v_north) or 1e-9
                        q.set_offsets(np.column_stack([gx.ravel(), gy.ravel()]))
                        q.set_UVC(np.full(gx.size, L * field.v_east / d), np.full(gx.size, L * field.v_north / d))
                comp_text.set_text(f"wind {e.wind.norm:.1f} m/s   current {e.current.norm:.2f} m/s")

                t = hist["t"]
                d_line.set_data(t, hist["d"]); ax_d.set_ylim(0, max(1.0, 1.1 * max(hist["d"])))
                v_line.set_data(t, hist["v"]); vdes_line.set_data(t, hist["vdes"])
                ax_v.set_ylim(0, max(1.0, 1.1 * max(max(hist["v"]), max(hist["vdes"]))))
                r_line.set_data(t, hist["r"])
                a = np.asarray(hist["a"])
                for i, line in enumerate(act_lines):
                    line.set_data(t, a[:, i])
                ax_d.set_xlim(0, max(60.0, t[-1]))

                fig.suptitle(f"Episode {ep + 1}/{args.episodes}   ·   step {e._step}/{e.max_steps}   ·   {Path(model_path).name}",
                             fontsize=11, x=0.05, ha="left")
                fig.canvas.draw()
                if args.save:
                    frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
                else:
                    fig.canvas.flush_events()
                    plt.pause(0.001)
                    if not plt.fignum_exists(fig.number):
                        return

            if done:
                break
        print(f"Episode {ep + 1}: return {ep_return:.0f}, median offset {np.median(hist['d']):.2f} m, "
              f"max offset {np.max(hist['d']):.2f} m")
        if args.steps is not None and total_steps >= args.steps:
            break

    if args.save and frames:
        from PIL import Image
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        imgs = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for f in frames]
        imgs[0].save(args.save, save_all=True, append_images=imgs[1:], duration=80, loop=0, optimize=True)
        print(f"Saved {len(imgs)} frames to {args.save}")
    elif not args.save:
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
