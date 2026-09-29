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


def group_label(method: str, force_limits=None) -> str:
    if method == "RARL" and force_limits is not None:
        return f"RARL {float(force_limits[0]):g} N"
    return method


def group_force(label: str) -> float:
    """Surge force limit of a group label; PPO counts as zero force."""
    parts = label.split()
    return float(parts[1]) if len(parts) == 3 and parts[0] == "RARL" else 0.0


def order_groups(labels) -> list[str]:
    return sorted(set(labels), key=lambda g: (g.startswith("RARL"), group_force(g), g))


def group_color(label: str) -> str:
    if not label.startswith("RARL"):
        return PPO_COLOR
    force = min(max(group_force(label), RAMP_FORCE_RANGE[0]), RAMP_FORCE_RANGE[1])
    position = math.log(force / RAMP_FORCE_RANGE[0]) / math.log(RAMP_FORCE_RANGE[1] / RAMP_FORCE_RANGE[0])
    return RARL_RAMP[round(position * (len(RARL_RAMP) - 1))]
