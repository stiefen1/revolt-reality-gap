"""
2D episode viewer (pygame). Replays recordings made by src/eval/recorder.py and shows what acts on the vessel.

    python -m scripts.view_episode                          # browse every run with recordings and pick with the arrow keys
    python -m scripts.view_episode --list                   # print what the browser would show
    python -m scripts.view_episode runs/eval/<run>/<suite>/episodes/<episode>.npz
    python -m scripts.view_episode a.npz b.npz              # side by side (e.g. RL vs NMPC on the same scenario)
    python -m scripts.view_episode a.npz --save out.gif     # headless export (works on IDUN: no display needed)

Keys:  space pause · ←/→ step · ↑/↓ speed · F follow/overview · 1-6 toggle layers
       (1 current field, 2 wind field, 3 force arrows, 4 EKF estimate, 5 measurements, 6 trail) · M jump to worst offset · R restart · S screenshot · Q quit

The viewer only reads .npz files; the training code never imports pygame.
"""

import argparse, math, os, sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.recorder import EpisodeRecorder  # noqa: E402

# --------------------------------------------------------------------------------------------- palette
BG, PANEL, GRID, INK, INK2, MUTED = (245, 247, 247), (255, 255, 255), (214, 223, 228), (18, 33, 46), (58, 78, 95), (107, 128, 149)
SEA, SEA_SOFT, SIGNAL = (28, 91, 133), (227, 237, 243), (196, 87, 26)
C_PATH, C_TRAIL, C_HULL, C_HULL_FILL, C_EST = (154, 165, 173), (28, 91, 133), (18, 33, 46), (214, 228, 238), (142, 68, 173)
C_FORCE = {"thrust": (46, 122, 92), "wind": (176, 58, 46), "current": (28, 91, 133), "damping": (150, 102, 15), "coriolis": (120, 120, 120)}
C_THR = [(46, 122, 92), (142, 68, 173), (176, 122, 22)]
C_WATER, C_AIR = (28, 91, 133), (176, 58, 46)


def rot(psi: float, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Body (x fwd, y stbd) -> (north, east) offsets."""
    c, s = math.cos(psi), math.sin(psi)
    return c * x - s * y, s * x + c * y


SIDE_COLORS = [(28, 91, 133), (196, 87, 26)]   # left / right episode: map header and time-series curves


class Episode:
    def __init__(self, path: str):
        d = EpisodeRecorder.load(path)
        self.path = path
        self.name = Path(path).stem
        self.meta = d["meta"]
        self.d = d
        if "force_thrust" not in d:  # recordings made before the summed thrust was stored
            d["force_thrust"] = d["force_thrust_0"] + d["force_thrust_1"] + d["force_thrust_2"]
        self.n = len(d["t"])
        s = d["states"]
        self.north, self.east, self.psi = s[:, 0], s[:, 1], s[:, 5]
        self.hull = np.asarray(self.meta.get("hull_body_xy", [[1.5, 0], [-1.5, 0.36], [-1.5, -0.36]]), float)
        self.thr_xy = np.asarray(self.meta.get("thruster_body_xy", [[-1.65, -0.15], [-1.65, 0.15], [1.15, 0.0]]), float)
        self.f_max = float(np.max(self.meta.get("thrust_f_max", [25.0])))
        self.force_scale = max(1e-6, float(np.max([np.abs(d[f"force_{k}"][:, :2]).max() for k in ("thrust", "wind", "current", "damping", "coriolis")] + [1.0])))
        self.wp = d["path_waypoints"]

    def force(self, i: int, key: str) -> np.ndarray:
        return self.d[f"force_{key}"][i]

    @property
    def short(self) -> str:
        """Who is driving, in a few characters: 'NMPC' or 'RL E03' (experiment id when the manifest has one)."""
        if self.meta.get("controller") == "nmpc":
            return "NMPC"
        man = self.meta.get("train_manifest") or {}
        eid = (man.get("experiment") or {}).get("id") or man.get("experiment_name")   # older manifests have no id
        return f"RL {eid}" if eid else "RL"

    @property
    def label(self) -> str:
        """Header for the map: controller, experiment and seed, e.g. 'RL · E03 · dr_Nr50_3e6 · seed 42'."""
        if self.meta.get("controller") == "nmpc":
            cp = self.meta.get("control_period_s")
            return "NMPC" + (f" · re-solved every {cp:g} s" if cp else "")
        man = self.meta.get("train_manifest") or {}
        parts = ["RL"]
        eid = (man.get("experiment") or {}).get("id")
        if eid: parts.append(str(eid))
        name = man.get("experiment_name") or self.meta.get("run_name")
        if name: parts.append(str(name))
        if man.get("seed") is not None: parts.append(f"seed {man['seed']}")
        return " · ".join(parts)

    @property
    def step_s(self) -> float:
        t = self.d["t"]
        return float(t[1] - t[0]) if len(t) > 1 else 1.0

    @property
    def duration_s(self) -> float:
        return float(self.d["t"][-1])

    def index_at(self, T: float) -> int:
        """Step index closest to time T (episodes may have different control periods)."""
        return int(min(self.n - 1, max(0, round(T / self.step_s))))


# --------------------------------------------------------------------------------------------- map panel
class MapView:
    def __init__(self, rect, ep: Episode, zoom_m: float = 14.0, side: int = 0, n_sides: int = 1):
        self.side, self.n_sides = side, n_sides
        self.rect = rect
        self.ep = ep
        self.zoom_m = zoom_m          # half-width in metres when following
        self.follow = True
        self.layers = {"current": True, "wind": True, "forces": True, "est": True, "meas": False, "trail": True}
        self.center = np.array([ep.north[0], ep.east[0]])
        self.scale = 1.0              # px per metre

    def set_view(self, i: int) -> None:
        x, y, w, h = self.rect
        if self.follow:
            self.center = np.array([self.ep.north[i], self.ep.east[i]])
            self.scale = min(w, h) / (2 * self.zoom_m)
        else:
            pts = np.vstack([self.ep.wp, np.column_stack([self.ep.north, self.ep.east])])
            lo, hi = pts.min(0) - 8, pts.max(0) + 8
            self.center = (lo + hi) / 2
            self.scale = min(w / (hi[1] - lo[1]), h / (hi[0] - lo[0]))

    def to_px(self, north, east) -> Tuple[float, float]:
        x, y, w, h = self.rect
        return (x + w / 2 + (np.asarray(east) - self.center[1]) * self.scale,
                y + h / 2 - (np.asarray(north) - self.center[0]) * self.scale)

    def draw(self, pg, surf, i: int, font, small) -> None:
        ep, d = self.ep, self.ep.d
        x, y, w, h = self.rect
        self.set_view(i)
        pg.draw.rect(surf, PANEL, self.rect)
        clip = surf.get_clip(); surf.set_clip(self.rect)

        # grid every 5 m
        step = 5 if self.scale > 6 else 25
        n0 = math.floor((self.center[0] - h / self.scale) / step) * step
        e0 = math.floor((self.center[1] - w / self.scale) / step) * step
        for k in range(0, int(2 * max(w, h) / self.scale / step) + 2):
            px = self.to_px(0, e0 + k * step)[0]; py = self.to_px(n0 + k * step, 0)[1]
            pg.draw.line(surf, GRID, (px, y), (px, y + h)); pg.draw.line(surf, GRID, (x, py), (x + w, py))

        # environmental fields (uniform in the model, so a grid of arrows shows direction/strength)
        for key, on, col in (("current", self.layers["current"], C_WATER), ("wind", self.layers["wind"], C_AIR)):
            if not on:
                continue
            beta, norm = d[f"{key}_actual"][i]
            ref = 0.3 if key == "current" else 12.0
            length = 0.25 + 0.75 * min(1.0, norm / ref)
            spacing = 48 if key == "current" else 96
            off = 0 if key == "current" else 24
            dn, de = math.cos(beta), math.sin(beta)
            for gx in range(x + off + 12, x + w, spacing):
                for gy in range(y + off + 12, y + h, spacing):
                    L = 14 * length
                    pg.draw.line(surf, col if key == "wind" else SEA_SOFT if norm < 0.005 else col,
                                 (gx - de * L, gy + dn * L), (gx + de * L, gy - dn * L), 1)
                    pg.draw.circle(surf, col, (int(gx + de * L), int(gy - dn * L)), 2)

        # reference path, targets, trail
        pts = list(zip(*self.to_px(ep.wp[:, 0], ep.wp[:, 1])))
        if len(pts) > 1:
            pg.draw.lines(surf, C_PATH, False, pts, 2)
        if self.layers["trail"] and i > 1:
            tr = list(zip(*self.to_px(ep.north[:i + 1], ep.east[:i + 1])))
            pg.draw.lines(surf, C_TRAIL, False, tr, 2)
        tg = d["targets"][i].reshape(-1, 2)
        for tn, te in tg:
            px, py = self.to_px(tn, te)
            pg.draw.polygon(surf, SIGNAL, [(px, py - 6), (px + 6, py), (px, py + 6), (px - 6, py)])

        # measurements (raw GPS/compass samples) and EKF estimate
        if self.layers["meas"]:
            m = d["measurements"][max(0, i - 30):i + 1]
            for mn, me in m[:, :2]:
                if not np.isnan(mn):
                    px, py = self.to_px(mn, me); pg.draw.circle(surf, (200, 160, 200), (int(px), int(py)), 2)
        if self.layers["est"]:
            xh = d["x_hat"][i]
            self._hull(pg, surf, xh[0], xh[1], xh[5], C_EST, None, width=1)
            P = d["P_pos_yaw"][i].reshape(3, 3)[:2, :2]
            vals, vecs = np.linalg.eigh(P)
            if np.all(vals > 0):
                ang = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
                a, b = 2 * math.sqrt(vals[1]) * self.scale, 2 * math.sqrt(vals[0]) * self.scale
                self._ellipse(pg, surf, self.to_px(xh[0], xh[1]), a, b, ang, C_EST)

        # hull, thrusters, forces
        n, e, psi = ep.north[i], ep.east[i], ep.psi[i]
        self._hull(pg, surf, n, e, psi, C_HULL, C_HULL_FILL, width=2)
        theta = np.asarray(ep.meta.get("fault_params", [1] * 6), float)
        for k in range(3):
            f = ep.force(i, f"thrust_{k}")
            mag = math.hypot(f[0], f[1])
            if mag < 1e-6:
                continue
            bx, by = ep.thr_xy[k]
            alpha = d["states"][i, 12 + k]
            L = 4.0 * mag / ep.f_max
            n0, e0 = rot(psi, np.array([bx]), np.array([by]))
            n1, e1 = rot(psi, np.array([bx + L * math.cos(alpha)]), np.array([by + L * math.sin(alpha)]))
            col = C_THR[k] if theta[3 + k] >= 0.999 else tuple(int(0.5 * c + 90) for c in C_THR[k])
            self._arrow(pg, surf, self.to_px(n + n0[0], e + e0[0]), self.to_px(n + n1[0], e + e1[0]), col, 4)
        if self.layers["forces"]:
            for key in ("wind", "current", "damping", "coriolis"):
                f = ep.force(i, key)
                if math.hypot(f[0], f[1]) < 1e-6:
                    continue
                L = 6.0 * np.array([f[0], f[1]]) / ep.force_scale
                dn, de = rot(psi, np.array([L[0]]), np.array([L[1]]))
                self._arrow(pg, surf, self.to_px(n, e), self.to_px(n + dn[0], e + de[0]), C_FORCE[key], 3)

        surf.set_clip(clip)
        pg.draw.rect(surf, GRID, self.rect, 1)
        # legend + scale bar
        lx, ly = x + 10, y + 44      # below the header banner
        for label, col in (("thrust", C_FORCE["thrust"]), ("wind", C_FORCE["wind"]), ("current", C_FORCE["current"]),
                           ("damping", C_FORCE["damping"]), ("coriolis", C_FORCE["coriolis"]), ("EKF", C_EST)):
            pg.draw.rect(surf, col, (lx, ly + 3, 14, 6)); surf.blit(small.render(label, True, INK2), (lx + 18, ly)); ly += 16
        bar = 5 * self.scale
        pg.draw.line(surf, INK, (x + w - 20 - bar, y + h - 14), (x + w - 20, y + h - 14), 2)
        surf.blit(small.render("5 m", True, INK2), (x + w - 20 - bar, y + h - 30))
        surf.blit(small.render(ep.name, True, MUTED), (x + 10, y + h - 20))
        # header: who is driving on this side, in the colour its curves have in the time series
        col = SIDE_COLORS[self.side % 2] if self.n_sides > 1 else INK
        side_txt = ("LEFT  " if self.side == 0 else "RIGHT  ") if self.n_sides > 1 else ""
        head = self.big.render(side_txt + ep.label, True, (255, 255, 255))
        bw = min(w - 20, head.get_width() + 20)
        bx = x + (w - bw) // 2
        pg.draw.rect(surf, col, (bx, y + 8, bw, head.get_height() + 10), border_radius=6)
        surf.blit(head, (bx + 10, y + 13), area=(0, 0, bw - 20, head.get_height()))

    def _hull(self, pg, surf, n, e, psi, col, fill, width):
        hn, he = rot(psi, self.ep.hull[:, 0], self.ep.hull[:, 1])
        pts = list(zip(*self.to_px(n + hn, e + he)))
        if fill:
            pg.draw.polygon(surf, fill, pts)
        pg.draw.polygon(surf, col, pts, width)

    @staticmethod
    def _arrow(pg, surf, p0, p1, col, width):
        p0, p1 = (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))
        pg.draw.line(surf, col, p0, p1, width)
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        for da in (2.6, -2.6):
            pg.draw.line(surf, col, p1, (p1[0] + 8 * math.cos(ang + da), p1[1] + 8 * math.sin(ang + da)), width)

    @staticmethod
    def _ellipse(pg, surf, center, a, b, ang_deg, col):
        cx, cy = float(center[0]), float(center[1])
        pts = []
        for k in range(36):
            t = 2 * math.pi * k / 36
            ex, ey = a * math.cos(t), b * math.sin(t)
            r = math.radians(-ang_deg)
            pts.append((cx + ex * math.cos(r) - ey * math.sin(r), cy + ex * math.sin(r) + ey * math.cos(r)))
        pg.draw.polygon(surf, col, pts, 1)


# --------------------------------------------------------------------------------------------- side panels
def draw_force_budget(pg, surf, rect, eps: List[Episode], T: float, font, small):
    x, y, w, h = rect
    pg.draw.rect(surf, PANEL, rect); pg.draw.rect(surf, GRID, rect, 1)
    surf.blit(font.render("Force budget (body frame)", True, INK), (x + 10, y + 8))
    keys = ("thrust", "wind", "current", "damping", "coriolis")
    rows = ("surge [N]", "sway [N]", "yaw [N·m]")
    row_h = (h - 40) / (3 * len(eps))
    for ei, ep in enumerate(eps):
        ii = ep.index_at(T)
        vals = {k: ep.force(ii, k) for k in keys}
        lim = max(1e-6, max(abs(vals[k][j]) for k in keys for j in range(3)))
        for j in range(3):
            ry = y + 36 + (ei * 3 + j) * row_h
            mid = x + w * 0.55
            half = w * 0.4
            pg.draw.line(surf, GRID, (mid, ry), (mid, ry + row_h - 6))
            pos = neg = 0.0
            for k in keys:
                v = vals[k][j] / lim * half
                if v >= 0:
                    pg.draw.rect(surf, C_FORCE[k], (mid + pos, ry + 4, max(1, v), row_h - 14)); pos += v
                else:
                    pg.draw.rect(surf, C_FORCE[k], (mid + neg + v, ry + 4, max(1, -v), row_h - 14)); neg += v
            net = sum(vals[k][j] for k in keys) / lim * half
            pg.draw.line(surf, INK, (mid + net, ry + 2), (mid + net, ry + row_h - 8), 2)
            label = rows[j] + (f"  ({ep.short})" if len(eps) > 1 else "")
            surf.blit(small.render(label, True, INK2), (x + 10, ry + 2))


def draw_series(pg, surf, rect, eps: List[Episode], T: float, font, small):
    x, y, w, h = rect
    pg.draw.rect(surf, PANEL, rect); pg.draw.rect(surf, GRID, rect, 1)
    panels = [
        ("Distance to path [m]", [("info_cross_track_error", C_TRAIL)], None),
        ("Speed vs target [m/s]", [("info_speed", C_TRAIL), ("info_target_speed", SIGNAL)], None),
        ("Reward terms", [("reward_path", C_FORCE["thrust"]), ("reward_speed", C_FORCE["current"]), ("reward_power", C_FORCE["damping"])], None),
        ("Position estimate error [m]", [("__est_err", C_EST)], None),
        ("Policy actions", [("__a0", C_THR[0]), ("__a1", C_THR[1]), ("__a2", C_THR[0]), ("__a3", C_THR[1])], (-1.1, 1.1)),
    ]
    if len(eps) > 1:   # legend: which colour is which side
        lx = x + w - 10
        for ei in (1, 0):
            txt = small.render(("left: " if ei == 0 else "right: ") + eps[ei].short, True, SIDE_COLORS[ei])
            lx -= txt.get_width() + 14; surf.blit(txt, (lx, y + 6))
    ph = (h - 10) / len(panels)
    colors2 = SIDE_COLORS
    for pi, (title, series, fixed) in enumerate(panels):
        py = y + 6 + pi * ph
        surf.blit(small.render(title, True, INK), (x + 10, py))
        gx0, gx1, gy0, gy1 = x + 10, x + w - 10, py + 16, py + ph - 6
        pg.draw.rect(surf, GRID, (gx0, gy0, gx1 - gx0, gy1 - gy0), 1)
        T_max = max(ep.duration_s for ep in eps) or 1.0
        all_vals = []
        curves = []
        for ei, ep in enumerate(eps):
            for si, (key, col) in enumerate(series):
                v = _series(ep, key)
                if v is None:
                    continue
                if len(eps) > 1:
                    col = colors2[ei] if len(series) == 1 else tuple(int(c * (0.6 + 0.4 * ei)) for c in col)
                curves.append((v, col, ep.d["t"]))
                all_vals.append(v[np.isfinite(v)])
        if not curves:
            continue
        lo, hi = (fixed if fixed else (0.0, max(1e-6, float(np.max(np.concatenate(all_vals)) * 1.05))))
        if fixed is None and lo == 0.0:
            lo = min(0.0, float(np.min(np.concatenate(all_vals))))
        for v, col, tt in curves:
            stride = max(1, len(v) // 600)   # keep the polyline light for long (0.2 s) recordings
            pts = [(gx0 + (gx1 - gx0) * tt[k] / T_max, gy1 - (gy1 - gy0) * (val - lo) / (hi - lo))
                   for k, val in list(enumerate(v))[::stride] if np.isfinite(val)]
            if len(pts) > 1:
                pg.draw.lines(surf, col, False, pts, 1)
        cx = gx0 + (gx1 - gx0) * min(1.0, T / T_max)
        pg.draw.line(surf, SIGNAL, (cx, gy0), (cx, gy1), 1)
        surf.blit(small.render(f"{hi:.2g}", True, MUTED), (gx1 - 34, gy0 + 2))
        surf.blit(small.render(f"{lo:.2g}", True, MUTED), (gx1 - 34, gy1 - 14))


def _series(ep: Episode, key: str) -> Optional[np.ndarray]:
    d = ep.d
    if key == "__est_err":
        return np.linalg.norm(d["states"][:, :2] - d["x_hat"][:, :2], axis=1)
    if key.startswith("__a"):
        k = int(key[3:])
        return d["action"][:, k] if d["action"].shape[1] > k else None
    return d[key] if key in d else None


def draw_info(pg, surf, rect, eps: List[Episode], T: float, font, small, speed: float, paused: bool):
    x, y, w, h = rect
    pg.draw.rect(surf, PANEL, rect); pg.draw.rect(surf, GRID, rect, 1)
    ep = eps[0]; d = ep.d; i = ep.index_at(T)
    lines = [f"t = {T:.0f} s / {ep.duration_s:.0f} s   {'PAUSED' if paused else f'x{speed:g}'}",
             f"{ep.meta.get('suite', '')} / {ep.meta.get('scenario', '')}   seed {ep.meta.get('episode_seed')}"]
    for ei, e2 in enumerate(eps):
        dd = e2.d; j = e2.index_at(T)
        lines.append(f"[{('LEFT ' if ei == 0 else 'RIGHT ') if len(eps) > 1 else ''}{e2.short}, {e2.step_s:g} s]  V {dd['info_speed'][j]:.2f}  V_des {dd['info_target_speed'][j]:.2f} m/s   "
                     f"offset {dd['info_cross_track_error'][j]:.2f} m   return {np.nansum(dd['reward'][:j + 1]):.0f}")
    wa, ca = d["wind_actual"][i], d["current_actual"][i]
    wn, cn = ep.meta["wind_nominal"], ep.meta["current_nominal"]
    lines.append(f"wind {wa[1]:.2f} m/s @ {math.degrees(wa[0]):.0f}°  (nominal {wn['norm']:.2f})    "
                 f"current {ca[1]:.3f} m/s @ {math.degrees(ca[0]):.0f}°  (nominal {cn['norm']:.3f})")
    th = ep.meta.get("fault_params", [1] * 6)
    if any(abs(v - 1) > 1e-9 for v in th):
        lines.append(f"faults theta = {np.round(th, 2).tolist()}")
    # randomized parameters that differ from nominal
    diffs = []
    for k, v in ep.meta.get("params", {}).items():
        val, nom = np.asarray(v["value"], float), np.asarray(v["nominal"], float)
        if val.shape == nom.shape and np.any(np.abs(val - nom) > 1e-9 * (1 + np.abs(nom))):
            rel = np.mean((val - nom) / np.where(np.abs(nom) > 1e-12, nom, 1)) * 100
            diffs.append(f"{k} {rel:+.0f}%")
    lines.append("params vs nominal: " + (", ".join(diffs[:8]) if diffs else "all nominal"))
    for li, line in enumerate(lines):
        surf.blit((font if li == 0 else small).render(line, True, INK if li < 2 else INK2), (x + 10, y + 8 + li * 18))


# --------------------------------------------------------------------------------------------- app
# --------------------------------------------------------------------------------------------- run browser
DEFAULT_ROOTS = ("runs/eval", "~/Code/idun_sync/runs/eval")
# experiment ids for runs trained before the `experiment:` block existed in the configs
NAME_TO_ID = {"baseline_3e6": "E02", "dr_Nr50_3e6": "E03", "dr_Nr25_3e6": "E03b", "dr_Nr40_120_3e6": "E03c", "dr_Nr75_3e6": "E03d"}
# one-line reminder of what each experiment randomized (shown next to the run; extend when a new experiment is added)
EXP_DESC = {"E02": "baseline, no DR", "E03": "N_r ±50 %", "E03b": "N_r ±25 %", "E03c": "N_r 0.4–1.2×", "E03d": "N_r ±75 %",
            "E05": "T_n 0.5–3 s", "E06": "propeller eff. 0.5–1.0", "E07": "wind ≤ 10, current ≤ 0.3",
            "E10": "N_r + propeller + weather, 5 s memory", "E10b": "N_r + propeller + weather, NO memory",
            "E10c": "N_r + propeller + weather, 10 s memory", "E10d": "N_r + propeller + weather, 5 s, big net",
            "E11": "N_r ±50 % + 5 s memory", "E11b": "N_r ±75 % + 5 s memory", "E11c": "baseline + memory, no DR",
            "E12a": "N_r + weather, 10 s memory", "E12b": "N_r + propeller, 10 s memory", "E12c": "N_r only, 10 s memory"}

# what each test set measures, in one line (shown under the columns)
SUITE_DESC = {
    "nominal": "The vessel the policy was built for, calm and mild weather. Shows what robustness COSTS (lower = better, baseline 0.25 m).",
    "nominal_random": "Same as nominal, but the vessel is dropped with random speed and heading: how fast does it get back on the path?",
    "damping_sweep": "Yaw damping N_r is wrong by a factor 0.25x ... 2x while the policy is not told. The main robustness test.",
    "propeller_fault": "The port propeller gives only 100 % ... 30 % of its thrust.",
    "weather": "Wind from 0 to 12 m/s with rising current; training of the baseline stopped at 5 m/s.",
    "mass_sweep": "Hull mass (and yaw inertia) 0.7x ... 1.5x nominal.",
    "actuator_lag": "Propellers respond slower or faster: time constant 0.5 ... 4 s (nominal 1 s).",
    "selection": "A mix of six situations (2 nominal, low damping, heavy hull, weak propeller, strong wind). Used to CHOOSE between policies.",
    "holdout": "Like selection but with other values and a combined fault. Reported once at the very end, never used to choose.",
}


def scenario_desc(name: str) -> str:
    """Plain-language meaning of a scenario name such as Nr_x0.5, eff_60 or wind8_cur0.15."""
    import re
    n = name[:-2] if name.endswith("_h") else name
    m = re.match(r"^Nr_x([\d.]+)$", n)
    if m:
        f = float(m[1]); how = "as the policy believes" if f == 1 else ("the vessel turns more easily and stops turning later" if f < 1 else "the vessel is sluggish in yaw")
        return f"Yaw damping is {f:g} x nominal: {how}."
    m = re.match(r"^eff_(\d+)$", n)
    if m: return f"Port propeller gives {m[1]} % of its thrust, starboard 100 %."
    m = re.match(r"^wind([\d.]+)_cur([\d.]+)$", n)
    if m: return f"Wind {float(m[1]):g} m/s and current {float(m[2]):g} m/s, nominal vessel."
    m = re.match(r"^m_x([\d.]+)$", n)
    if m: return f"Hull mass {float(m[1]):g} x nominal (yaw inertia follows)."
    m = re.match(r"^Tn_([\d.]+)$", n)
    if m: return f"Propeller time constant {float(m[1]):g} s (nominal 1 s)."
    if n in ("calm", "nominal_calm"): return "Nominal vessel, no wind and no current."
    if n in ("mild", "nominal_mild"): return "Nominal vessel, wind 3 m/s and current 0.05 m/s."
    if n.startswith("combo"): return "Several faults at once: low yaw damping, weak propeller and wind."
    return ""


def _natural(s: str):
    import re
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s or "")]


def scan_runs(roots=DEFAULT_ROOTS) -> List[Dict]:
    """
    Every run folder that has recordings, ready for the browser. No pygame needed.

    Returns a list of {label, exp, name, seed, controller, root, dir, suites}, where
    suites[suite][scenario] = [{ep, seed, path, cte_rms, lost, start}, ...] sorted by episode. Recordings that are
    not in the folder's results.csv (left over from an older evaluation protocol) are skipped.
    """
    import csv, json, re
    pat = re.compile(r"^(?P<scen>.+)_ep(?P<ep>\d+)_seed(?P<seed>\d+)$")
    runs: List[Dict] = []
    for root in roots:
        rp = Path(os.path.expanduser(str(root)))
        if not rp.is_dir():
            continue
        tag = "idun" if "idun_sync" in str(rp) else "local"
        for run_dir in sorted(d for d in rp.iterdir() if d.is_dir()):
            suites: Dict[str, Dict[str, List[Dict]]] = {}
            meta: Dict = {}
            for ep_dir in sorted(run_dir.glob("*/episodes")):
                files = sorted(ep_dir.glob("*.npz"))
                if not files:
                    continue
                suite_dir = ep_dir.parent
                rows = {}
                if (suite_dir / "results.csv").exists():
                    with open(suite_dir / "results.csv") as f:
                        for r in csv.DictReader(f):
                            rows[(r["scenario"], int(r["episode"]), int(r["seed"]))] = r
                if not meta and (suite_dir / "summary.json").exists():
                    try:
                        meta = json.load(open(suite_dir / "summary.json")).get("meta", {})
                    except Exception:
                        meta = {}
                for fp in files:
                    m = pat.match(fp.stem)
                    if not m:
                        continue
                    key = (m["scen"], int(m["ep"]), int(m["seed"]))
                    if rows and key not in rows:
                        continue                                    # stale recording from an earlier protocol
                    r = rows.get(key, {})
                    suites.setdefault(suite_dir.name, {}).setdefault(m["scen"], []).append({
                        "ep": key[1], "seed": key[2], "path": str(fp),
                        "cte_rms": float(r["cte_rms"]) if r.get("cte_rms") else float("nan"),
                        "lost": str(r.get("lost_path", "")).lower() == "true", "start": r.get("start", "")})
            if not suites:
                continue
            for scen in suites.values():
                for eps_ in scen.values():
                    eps_.sort(key=lambda e: e["ep"])
            man = meta.get("train_manifest") or {}
            name = man.get("experiment_name") or run_dir.name
            exp = (man.get("experiment") or {}).get("id") or NAME_TO_ID.get(name, "")
            is_nmpc = run_dir.name.startswith("nmpc")
            controller = "NMPC" if is_nmpc else "RL"
            seed = man.get("seed")
            shown = name if exp else run_dir.name                  # runs without an experiment id: the folder name tells them apart
            label = f"{controller:4s} {exp:5s} {shown}" + (f"  seed {seed}" if seed is not None else "")
            runs.append({"label": label, "desc": EXP_DESC.get(exp, ""), "exp": exp, "name": name, "seed": seed, "controller": controller, "root": tag,
                         "dir": str(run_dir), "suites": suites})
    runs.sort(key=lambda r: (r["controller"] != "RL", _natural(r["exp"]) if r["exp"] else [chr(127)], _natural(r["name"]), r["seed"] or 0, r["root"]))
    return runs


class Browser:
    """Four columns (run, suite, scenario, episode). Enter plays; C picks a second run to compare on the same episode."""
    COLS = ("Run", "Suite", "Scenario", "Episode")

    def __init__(self, runs: List[Dict]):
        self.runs = runs
        self.col = 0
        self.sel = [0, 0, 0, 0]
        self.scroll = [0, 0, 0, 0]
        self.compare: Optional[Dict] = None        # the episode chosen as LEFT while picking the RIGHT run
        self.cmp_sel = 0
        self.message = ""
        self.hit: List[Tuple[Tuple[int, int, int, int], int, int]] = []   # (rect, column, index) for mouse clicks

    # ---- data for the current selection
    def items(self, col: int) -> List:
        if not self.runs: return []
        run = self.runs[min(self.sel[0], len(self.runs) - 1)]
        if col == 0: return self.runs
        suites = list(run["suites"])
        if col == 1: return suites
        suite = suites[min(self.sel[1], len(suites) - 1)]
        scens = list(run["suites"][suite])
        if col == 2: return scens
        return run["suites"][suite][scens[min(self.sel[2], len(scens) - 1)]]

    def current(self) -> Optional[Dict]:
        eps_ = self.items(3)
        if not eps_: return None
        run = self.runs[self.sel[0]]; suite = self.items(1)[self.sel[1]]; scen = self.items(2)[self.sel[2]]
        e = eps_[min(self.sel[3], len(eps_) - 1)]
        return {"run": run, "suite": suite, "scenario": scen, **e}

    def partners(self) -> List[Dict]:
        """Other runs that recorded the same suite / scenario / seed as the episode chosen for comparison."""
        c = self.compare; out = []
        for r in self.runs:
            if r is c["run"]: continue
            for e in r["suites"].get(c["suite"], {}).get(c["scenario"], []):
                if e["seed"] == c["seed"]:
                    out.append({"run": r, **e})
        return out

    def clamp(self) -> None:
        for c in range(4):
            n = len(self.items(c))
            self.sel[c] = max(0, min(self.sel[c], n - 1))

    def move(self, d: int) -> None:
        if self.compare is not None:
            self.cmp_sel = max(0, min(self.cmp_sel + d, len(self.partners()) - 1)); return
        self.sel[self.col] += d
        for c in range(self.col + 1, 4):
            self.sel[c] = 0; self.scroll[c] = 0
        self.clamp()

    def enter(self) -> Optional[List[str]]:
        if self.compare is not None:
            ps = self.partners()
            if not ps: return None
            paths = [self.compare["path"], ps[self.cmp_sel]["path"]]; self.compare = None
            return paths
        if self.col < 3:
            self.col += 1; return None
        cur = self.current()
        return [cur["path"]] if cur else None

    def start_compare(self) -> None:
        cur = self.current()
        if not cur: return
        self.compare = cur; self.cmp_sel = 0
        if not self.partners():
            self.message = "No other run has a recording of this exact episode (same suite, scenario and seed)."
            self.compare = None
        else:
            self.message = ""

    # ---- drawing
    def draw(self, pg, surf, font, small, big) -> None:
        W, H = surf.get_size()
        surf.fill(BG); self.hit = []
        surf.blit(big.render("ReVolt episode viewer — choose a recording", True, INK), (16, 12))
        n_rec = sum(len(e) for r in self.runs for s in r["suites"].values() for e in s.values())
        surf.blit(small.render(f"{len(self.runs)} runs, {n_rec} recordings   ·   RL = policy, NMPC = model-predictive baseline   ·   "
                               f"RMS = cross-track error after 30 s [m]", True, MUTED), (16, 36))
        top, bottom = 64, H - 108
        widths = [0.47, 0.14, 0.16, 0.23]
        x = 12
        row_h = 20
        for c in range(4):
            w = int((W - 24) * widths[c]); rect = (x, top, w - 8, bottom - top)
            active = (c == self.col and self.compare is None)
            pg.draw.rect(surf, PANEL, rect); pg.draw.rect(surf, SEA if active else GRID, rect, 2 if active else 1)
            surf.blit(font.render(self.COLS[c], True, SEA if active else INK2), (x + 8, top + 6))
            items = self.items(c); visible = max(1, (bottom - top - 34) // row_h)
            if self.sel[c] < self.scroll[c]: self.scroll[c] = self.sel[c]
            if self.sel[c] >= self.scroll[c] + visible: self.scroll[c] = self.sel[c] - visible + 1
            for k in range(self.scroll[c], min(len(items), self.scroll[c] + visible)):
                it = items[k]; ry = top + 30 + (k - self.scroll[c]) * row_h
                r = (x + 4, ry, w - 16, row_h - 2)
                if k == self.sel[c]:
                    pg.draw.rect(surf, SEA if active else SEA_SOFT, r, border_radius=3)
                col = (255, 255, 255) if (k == self.sel[c] and active) else INK
                if c == 0:
                    txt = f"{it['label']}"; tail = (it["desc"] + "   " if it["desc"] else "") + f"[{it['root']}]"
                elif c == 3:
                    txt = f"ep {it['ep']}   seed {it['seed']}"
                    tail = ("LOST  " if it["lost"] else "") + (f"RMS {it['cte_rms']:.2f}" if it["cte_rms"] == it["cte_rms"] else "")
                else:
                    txt, tail = str(it), ""
                    if c == 1:
                        n = sum(len(v) for v in self.runs[self.sel[0]]["suites"][it].values()); tail = f"{n}"
                ts = small.render(tail, True, (255, 220, 200) if (k == self.sel[c] and active) else (SIGNAL if "LOST" in tail else MUTED)) if tail else None
                surf.blit(small.render(txt, True, col), (x + 10, ry + 3), area=(0, 0, w - 40 - (ts.get_width() if ts else 0), row_h))
                if ts:
                    surf.blit(ts, (x + w - 22 - ts.get_width(), ry + 3))
                self.hit.append((r, c, k))
            if len(items) > visible:
                surf.blit(small.render(f"{self.scroll[c] + 1}–{min(len(items), self.scroll[c] + visible)} of {len(items)}", True, MUTED), (x + w - 110, top + 8))
            x += w
        # footer: what is selected, and what the keys do
        cur = self.current(); fy = bottom + 10
        if cur:
            what = cur["run"]["desc"] or cur["run"]["name"]
            surf.blit(font.render(f"Selected:  {cur['run']['exp'] or cur['run']['controller']} ({what}), seed {cur['run']['seed']}  ·  "
                                  f"{cur['suite']} / {cur['scenario']}  ·  episode {cur['ep']}", True, INK), (16, fy))
            surf.blit(small.render(f"Suite {cur['suite']}:  {SUITE_DESC.get(cur['suite'], '')}", True, INK2), (16, fy + 21))
            surf.blit(small.render(f"Scenario {cur['scenario']}:  {scenario_desc(cur['scenario'])}", True, INK2), (16, fy + 38))
        if self.message:
            surf.blit(small.render(self.message, True, SIGNAL), (16, fy + 55))
        surf.blit(small.render("↑/↓ move · ←/→ column · Enter open / play · C compare with another run on the same episode · mouse click and wheel · Q quit",
                               True, MUTED), (16, H - 24))
        if self.compare is not None:
            self._draw_compare(pg, surf, font, small, big)

    def _draw_compare(self, pg, surf, font, small, big) -> None:
        W, H = surf.get_size(); ps = self.partners()
        w, h = int(W * 0.62), min(H - 120, 110 + 20 * len(ps))
        x, y = (W - w) // 2, (H - h) // 2
        shade = pg.Surface((W, H), pg.SRCALPHA); shade.fill((18, 33, 46, 110)); surf.blit(shade, (0, 0))
        pg.draw.rect(surf, PANEL, (x, y, w, h), border_radius=8); pg.draw.rect(surf, SEA, (x, y, w, h), 2, border_radius=8)
        c = self.compare
        surf.blit(big.render("Compare on the same episode", True, INK), (x + 16, y + 12))
        surf.blit(small.render(f"LEFT:   {c['run']['label'].strip()}   ·   {c['suite']} / {c['scenario']} · episode {c['ep']} (seed {c['seed']})   RMS {c['cte_rms']:.2f}",
                               True, SIDE_COLORS[0]), (x + 16, y + 40))
        surf.blit(small.render("RIGHT:  choose a run below, Enter to play, Esc to cancel", True, SIDE_COLORS[1]), (x + 16, y + 58))
        visible = max(1, (h - 96) // 20); start = max(0, min(self.cmp_sel - visible + 1, len(ps) - visible)) if self.cmp_sel >= visible else 0
        for k in range(start, min(len(ps), start + visible)):
            ry = y + 84 + (k - start) * 20; r = (x + 10, ry, w - 20, 18)
            if k == self.cmp_sel: pg.draw.rect(surf, SIDE_COLORS[1], r, border_radius=3)
            col = (255, 255, 255) if k == self.cmp_sel else INK
            surf.blit(small.render(f"{ps[k]['run']['label']:44s} {ps[k]['run']['desc']}", True, col), (x + 16, ry + 2))
            tail = small.render(("LOST  " if ps[k]["lost"] else "") + f"RMS {ps[k]['cte_rms']:.2f}", True, col)
            surf.blit(tail, (x + w - 26 - tail.get_width(), ry + 2))
            self.hit.append((r, -1, k))

    def click(self, pos) -> Optional[List[str]]:
        for (rx, ry, rw, rh), c, k in reversed(self.hit):
            if rx <= pos[0] <= rx + rw and ry <= pos[1] <= ry + rh:
                if c == -1:
                    if self.compare is not None:
                        if self.cmp_sel == k: return self.enter()
                        self.cmp_sel = k
                    return None
                if self.compare is None:
                    again = (self.col == c and self.sel[c] == k)
                    self.col = c; self.sel[c] = k
                    for cc in range(c + 1, 4): self.sel[cc] = 0; self.scroll[cc] = 0
                    self.clamp()
                    if again and c == 3: return self.enter()      # second click on the same episode plays it
                return None
        return None


def browse(pg, screen, fonts, browser: Browser) -> Optional[List[str]]:
    """Run the picker until the user chooses recordings (returns their paths) or quits (returns None)."""
    font, small, big = fonts
    clock = pg.time.Clock()
    while True:
        for ev in pg.event.get():
            if ev.type == pg.QUIT: return None
            if ev.type == pg.KEYDOWN:
                if ev.key == pg.K_q: return None
                if ev.key == pg.K_ESCAPE:
                    if browser.compare is not None: browser.compare = None
                    else: return None
                elif ev.key == pg.K_UP: browser.move(-1)
                elif ev.key == pg.K_DOWN: browser.move(1)
                elif ev.key == pg.K_PAGEUP: browser.move(-15)
                elif ev.key == pg.K_PAGEDOWN: browser.move(15)
                elif ev.key == pg.K_LEFT and browser.compare is None: browser.col = max(0, browser.col - 1)
                elif ev.key == pg.K_RIGHT and browser.compare is None: browser.col = min(3, browser.col + 1)
                elif ev.key == pg.K_c and browser.compare is None: browser.start_compare()
                elif ev.key in (pg.K_RETURN, pg.K_KP_ENTER):
                    paths = browser.enter()
                    if paths: return paths
            elif ev.type == pg.MOUSEBUTTONDOWN and ev.button == 1:
                paths = browser.click(ev.pos)
                if paths: return paths
            elif ev.type == pg.MOUSEWHEEL:
                browser.move(-ev.y)
        browser.draw(pg, screen, font, small, big)
        pg.display.flip(); clock.tick(30)


def play(pg, screen, fonts, paths: List[str], args, from_browser: bool = False) -> str:
    """Replay one or two recordings. Returns "quit", or "browse" when the user asks to go back to the run list."""
    font, small, big = fonts
    W, H = screen.get_size()
    eps = [Episode(p) for p in paths[:2]]
    map_w = int(W * (0.6 if len(eps) == 1 else 0.66))
    info_h = 118 + 18 * len(eps)
    maps = []
    for k, ep in enumerate(eps):
        mw = map_w if len(eps) == 1 else map_w // 2
        maps.append(MapView((k * mw, 0, mw, H - info_h), ep, zoom_m=args.zoom, side=k, n_sides=len(eps)))
        maps[-1].big = big
        maps[-1].follow = not args.overview
    right = (map_w, 0, W - map_w, H - info_h)
    budget_h = 110 + 80 * len(eps)
    budget_rect = (right[0], 0, right[2], budget_h)
    series_rect = (right[0], budget_h, right[2], H - info_h - budget_h)
    info_rect = (0, H - info_h, W, info_h)

    T, speed, paused, running = 0.0, args.speed, False, True   # T = episode time in seconds (master clock)
    T_max = max(ep.duration_s for ep in eps)
    step_s = min(ep.step_s for ep in eps)
    clock = pg.time.Clock()
    frames = []
    outcome = "quit"
    help_line = ("space pause · ←/→ step · ↑/↓ speed · F follow · 1-6 layers · M worst offset · R restart · S screenshot · "
                 + ("B back to the run list · " if from_browser else "") + "Q quit")

    while running:
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                running = False
            elif ev.type == pg.KEYDOWN:
                if ev.key == pg.K_q: running = False
                elif ev.key in (pg.K_b, pg.K_ESCAPE, pg.K_BACKSPACE):
                    running = False; outcome = "browse" if from_browser else "quit"
                elif ev.key == pg.K_SPACE: paused = not paused
                elif ev.key == pg.K_RIGHT: T = min(T_max, T + step_s); paused = True
                elif ev.key == pg.K_LEFT: T = max(0.0, T - step_s); paused = True
                elif ev.key == pg.K_UP: speed = min(64, speed * 2)
                elif ev.key == pg.K_DOWN: speed = max(0.125, speed / 2)
                elif ev.key == pg.K_f:
                    for m in maps: m.follow = not m.follow
                elif ev.key == pg.K_r: T = 0.0
                elif ev.key == pg.K_m:  # jump to the largest cross-track error
                    T = float(eps[0].d["t"][int(np.nanargmax(eps[0].d["info_cross_track_error"]))]); paused = True
                elif ev.key == pg.K_s: pg.image.save(screen, f"viewer_{eps[0].name}_{int(T)}.png")
                elif pg.K_1 <= ev.key <= pg.K_6:
                    key = ["current", "wind", "forces", "est", "meas", "trail"][ev.key - pg.K_1]
                    for m in maps: m.layers[key] = not m.layers[key]

        screen.fill(BG)
        for m in maps:
            m.draw(pg, screen, m.ep.index_at(T), font, small)
        draw_force_budget(pg, screen, budget_rect, eps, T, font, small)
        draw_series(pg, screen, series_rect, eps, T, font, small)
        draw_info(pg, screen, info_rect, eps, T, font, small, speed, paused)
        screen.blit(small.render(help_line, True, MUTED), (10, H - 18))
        pg.display.flip()

        if args.save:
            frames.append(pg.surfarray.array3d(screen).swapaxes(0, 1).copy())
            T += args.every * max(step_s, 1.0)      # one frame per `every` seconds of episode time
            if T > T_max:
                running = False
        else:
            dt = clock.tick(args.fps) / 1000.0
            if not paused:
                T += dt * speed                    # speed = episode seconds per real second
                if T >= T_max:
                    T = T_max; paused = True

    if args.save and frames:
        from PIL import Image
        imgs = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for f in frames]
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        imgs[0].save(args.save, save_all=True, append_images=imgs[1:], duration=int(1000 * args.every / max(1, args.fps)), loop=0, optimize=True)
        print(f"Saved {len(imgs)} frames -> {args.save}")
    return outcome


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay recorded ReVolt episodes. Without arguments: browse all runs and pick one.")
    ap.add_argument("episodes", nargs="*", help="one or two .npz recordings (omit to open the run browser)")
    ap.add_argument("--root", action="append", default=None,
                    help=f"folder with evaluation runs to browse (repeatable; default: {', '.join(DEFAULT_ROOTS)})")
    ap.add_argument("--list", action="store_true", help="print the runs the browser would show and exit (no window)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed: episode seconds per real second")
    ap.add_argument("--zoom", type=float, default=14.0, help="half-width of the follow view in metres")
    ap.add_argument("--overview", action="store_true", help="start with the whole path in view")
    ap.add_argument("--save", type=str, default=None, help="write a GIF instead of opening a window (headless)")
    ap.add_argument("--every", type=int, default=2, help="with --save: one frame per N seconds of episode time")
    ap.add_argument("--size", type=str, default="1440x860")
    args = ap.parse_args()

    runs = None
    if not args.episodes:
        if args.save:
            ap.error("--save needs the recording(s) as arguments")
        runs = scan_runs(args.root or DEFAULT_ROOTS)
        if args.list or not runs:
            for r in runs:
                n = sum(len(e) for s in r["suites"].values() for e in s.values())
                print(f"{r['label']:60s} [{r['root']:5s}] {n:4d} recordings   suites: {', '.join(r['suites'])}")
            if not runs:
                print("No recordings found under:", ", ".join(args.root or DEFAULT_ROOTS))
            return

    if args.save:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame as pg
    pg.init()
    W, H = (int(v) for v in args.size.split("x"))
    if not args.save:                                   # never open a window larger than the screen (it would be cut off)
        try:
            dw, dh = pg.display.get_desktop_sizes()[0]
            W, H = min(W, dw - 20), min(H, dh - 90)
        except Exception:
            pass
    screen = pg.display.set_mode((W, H))
    pg.display.set_caption("ReVolt episode viewer")
    mono = "menlo,dejavusansmono,monospace"
    fonts = (pg.font.SysFont(mono, 14), pg.font.SysFont(mono, 12), pg.font.SysFont(mono, 16, bold=True))

    if runs is None:
        play(pg, screen, fonts, args.episodes, args)
    else:
        browser = Browser(runs)
        while True:
            paths = browse(pg, screen, fonts, browser)
            if not paths or play(pg, screen, fonts, paths, args, from_browser=True) == "quit":
                break
    pg.quit()


if __name__ == "__main__":
    main()
