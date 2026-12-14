"""Rigidity of the GSO object parts: the fingertip contact stiffness table K5 (`configs/objects/k5.yaml`) and the
rigidity scale r in [0, 1] built on it. Read by the asset build (per-point rigidity of a cloud), the softness
simulation (`tacfind/envs/softness.py`: per-part contact stiffness and the target's per-point rigidity) and the
report.

K5 is in N/mm throughout this module; a rigid part has K5 = inf (r = 1).
"""

from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
TABLE = REPO / "configs" / "objects" / "k5.yaml"


def load(path: Path = TABLE) -> tuple[dict[str, dict[str, tuple[float, float, float]]], dict]:
    """The K5 table {object: {part: (nominal, lo, hi) N/mm, inf for rigid}} and its scale {soft, rigid} N/mm."""
    t = yaml.safe_load(path.read_text())
    rigid = (np.inf,) * 3
    rows = {o: {p: rigid if v == "rigid" else tuple(float(x) for x in v) for p, v in parts.items()}
            for o, parts in t["objects"].items()}
    return rows, t["scale"]


def rigidity(k5, soft: float = 0.05, rigid: float = 30.0):
    """r = clip((log10 K5 - log10 soft) / log10(rigid / soft), 0, 1); inf -> 1. Works on floats, numpy and torch.

    Args:
        k5: fingertip contact stiffness, N/mm, any shape.
        soft, rigid: K5 at r = 0 and r = 1, N/mm.
    """
    if hasattr(k5, "clamp"):  # torch tensor
        return ((k5.log10() - np.log10(soft)) / np.log10(rigid / soft)).clamp(0.0, 1.0)
    return np.clip((np.log10(np.asarray(k5, float)) - np.log10(soft)) / np.log10(rigid / soft), 0.0, 1.0)


def k5_of(r, soft: float = 0.05, rigid: float = 30.0):
    """Inverse of `rigidity` on [0, 1]: K5 = soft * (rigid / soft)^r, N/mm (numpy or torch)."""
    return soft * (rigid / soft) ** r


def part_k5(name: str, part_names: list[str], table: dict | None = None) -> np.ndarray:
    """(n_parts, 3) [nominal, lo, hi] K5 (N/mm, inf = rigid) of one object's parts, in `part_names` order."""
    table = table if table is not None else load()[0]
    return np.array([table[name][p] for p in part_names], float)
