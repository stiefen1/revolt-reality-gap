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
SUM_RANGE = (10.0, 45.0)  # Sum of the three limits for "<surge>/<sway>/<yaw>" groups (5/5/0 to 10/30/5).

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
        "savefig.dpi": 300,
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
    """ "PPO", "RARL <surge> N" when sway = surge and yaw = 0.4 x surge (the force
    sweep), otherwise "RARL <surge>/<sway>/<yaw>" (e.g. the yaw sweep)."""
    if method != "RARL" or force_limits is None:
        return method
    surge, sway, yaw = (float(f) for f in force_limits)
    if sway == surge and math.isclose(yaw, 0.4 * surge):
        label = f"RARL {surge:g} N"
    else:
        label = f"RARL {surge:g}/{sway:g}/{yaw:g}"
    return label


def run_label(method: str, info: dict) -> str:
    """Group label of a run from its run_info.json. A warm-started run (protagonist
    initialized from a PPO model) gets " warm"; with zero force limits it is PPO
    trained further without disturbance, the warm start's baseline, labelled "PPO".
    An adversary force cost adds " c<cost>" and a force ramp " ramp<rounds>"."""
    force = info.get("force_limits")
    if method == "RARL" and info.get("init_protagonist_from"):
        if force is not None and not any(force):
            return "PPO"
        return group_label(method, force) + " warm"
    label = group_label(method, force)
    if method == "RARL" and info.get("adversary_force_cost"):
        label += f" c{info['adversary_force_cost']:g}"
    if method == "RARL" and info.get("force_ramp_rounds"):
        label += f" ramp{info['force_ramp_rounds']}"
    return label


def display_label(label: str) -> str:
    """Label as written in the report: "RARL 10/10/0" -> "RARL [10, 10, 0]", "RARL 0 N" -> "RARL [0, 0, 0]"."""
    if not label.startswith("RARL"):
        return label
    return "RARL [" + ", ".join(f"{f:g}" for f in force_limits(label)) + "]"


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


def group_force(label: str) -> float:
    """Surge force limit of a group label; PPO counts as zero force."""
    return group_limits(label)[0]


# RARL groups of the plot being drawn, set by order_groups. group_color spreads them over the
# whole ramp (lightest to darkest), so groups with close limits still get clearly different shades.
_plot_rarl_groups: list[str] = []


def order_groups(labels) -> list[str]:
    """PPO first, then RARL by increasing force limits. Also remembers the RARL groups for group_color."""
    groups = sorted(set(labels), key=lambda g: (g.startswith("RARL"), group_limits(g), g))
    _plot_rarl_groups[:] = [g for g in groups if g.startswith("RARL")]
    return groups


def group_color(label: str) -> str:
    if not label.startswith("RARL"):
        return PPO_COLOR
    if label in _plot_rarl_groups and len(_plot_rarl_groups) > 1:
        position = _plot_rarl_groups.index(label) / (len(_plot_rarl_groups) - 1)
        return mpl.colors.to_hex(mpl.colors.LinearSegmentedColormap.from_list("rarl", RARL_RAMP)(position))
    limits = group_limits(label)
    if len(limits) == 3:
        # "<surge>/<sway>/<yaw>" groups may differ in any limit (yaw sweep, sway test, 5/5/0 vs 15/5/0),
        # so the shade follows the sum of the limits, blended continuously along the ramp so close
        # settings still get different shades.
        total = min(max(sum(limits), SUM_RANGE[0]), SUM_RANGE[1])
        position = math.log(total / SUM_RANGE[0]) / math.log(SUM_RANGE[1] / SUM_RANGE[0])
        return mpl.colors.to_hex(mpl.colors.LinearSegmentedColormap.from_list("rarl", RARL_RAMP)(position))
    force = min(max(limits[0], RAMP_FORCE_RANGE[0]), RAMP_FORCE_RANGE[1])
    position = math.log(force / RAMP_FORCE_RANGE[0]) / math.log(RAMP_FORCE_RANGE[1] / RAMP_FORCE_RANGE[0])
    return RARL_RAMP[round(position * (len(RARL_RAMP) - 1))]
