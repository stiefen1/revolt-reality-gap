"""Shared colours, group ordering and matplotlib style for the result plots.

PPO gets its own hue. RARL groups share one blue ramp, light to dark with
increasing adversary force, so the force level reads as a magnitude.
"""

import math

import matplotlib as mpl

PPO_COLOR = "#eb6834"
# Blue ramp steps 250-650; step 250 is the lightest that stays visible on white.
RARL_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
RAMP_FORCE_RANGE = (1.0, 15.0)  # Newton; forces outside are clipped to the ends.

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 150,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "lines.linewidth": 1.5,
        "legend.frameon": False,
        "legend.labelcolor": INK_SECONDARY,
    })


def group_label(method: str, force_limits=None, adversary_prob=None) -> str:
    """ "PPO", "RARL <surge> N" when sway = surge and yaw = 0.4 x surge (the force
    sweep), otherwise "RARL <surge>/<sway>/<yaw>" (e.g. the yaw sweep). Runs that
    recorded an adversary probability (run_info.json) get " p<prob>" appended,
    e.g. "RARL 10/5/0 p0.5"; older runs always had the adversary on."""
    if method != "RARL" or force_limits is None:
        return method
    surge, sway, yaw = (float(f) for f in force_limits)
    if sway == surge and math.isclose(yaw, 0.4 * surge):
        label = f"RARL {surge:g} N"
    else:
        label = f"RARL {surge:g}/{sway:g}/{yaw:g}"
    return label if adversary_prob is None else f"{label} p{float(adversary_prob):g}"


def run_label(method: str, info: dict) -> str:
    """Group label of a run from its run_info.json. A warm-started run (protagonist
    initialized from a PPO model) gets " warm"; with zero force limits it is PPO
    trained further without disturbance, the warm start's baseline, labelled "PPO"."""
    force = info.get("force_limits")
    if method == "RARL" and info.get("init_protagonist_from"):
        if force is not None and not any(force):
            return "PPO"
        return group_label(method, force, info.get("adversary_prob")) + " warm"
    return group_label(method, force, info.get("adversary_prob"))


def group_limits(label: str) -> tuple[float, ...]:
    """Force limits of a group label: (surge,) or (surge, sway, yaw); PPO is (0,)."""
    parts = label.split()
    if parts[0] != "RARL" or len(parts) < 2:
        return (0.0,)
    return tuple(float(f) for f in parts[1].split("/"))


def force_limits(label: str) -> tuple[float, float, float]:
    """[surge, sway, yaw] limits of a RARL group label; "RARL <f> N" means [f, f, 0.4 f]."""
    limits = group_limits(label)
    return limits if len(limits) == 3 else (limits[0], limits[0], 0.4 * limits[0])


def adversary_prob(label: str) -> float:
    """Adversary probability of a group label ("... p0.5"); 1.0 without one."""
    probs = [float(part[1:]) for part in label.split()[2:] if part.startswith("p")]
    return probs[0] if probs else 1.0


def group_force(label: str) -> float:
    """Surge force limit of a group label; PPO counts as zero force."""
    return group_limits(label)[0]


def order_groups(labels) -> list[str]:
    """PPO first, then RARL by increasing force limits."""
    return sorted(set(labels), key=lambda g: (g.startswith("RARL"), group_limits(g), g))


def group_color(label: str) -> str:
    if not label.startswith("RARL"):
        return PPO_COLOR
    limits = group_limits(label)
    if " p" in label:  # Adversary probability sweep: the shade follows the probability.
        position = adversary_prob(label)
    elif len(limits) == 3:  # Yaw sweep: groups differ in yaw, so the shade follows yaw (0-10 Nm).
        position = min(max(limits[2] / 10.0, 0.0), 1.0)
    else:
        force = min(max(limits[0], RAMP_FORCE_RANGE[0]), RAMP_FORCE_RANGE[1])
        position = math.log(force / RAMP_FORCE_RANGE[0]) / math.log(RAMP_FORCE_RANGE[1] / RAMP_FORCE_RANGE[0])
    return RARL_RAMP[round(position * (len(RARL_RAMP) - 1))]
