"""Group labels shared by the evaluation and plotting scripts: "PPO" or "RARL <force> N"."""


def group_label(method: str, force_limits=None) -> str:
    if method == "RARL" and force_limits is not None:
        return f"RARL {float(force_limits[0]):g} N"
    return method


def group_force(label: str) -> float:
    """Surge force limit of a group label; PPO counts as zero force."""
    parts = label.split()
    return float(parts[1]) if len(parts) == 3 and parts[0] == "RARL" else 0.0


def order_groups(labels) -> list[str]:
    """PPO first, then RARL by increasing force."""
    return sorted(set(labels), key=lambda g: (g.startswith("RARL"), group_force(g), g))
