"""Material table of the GSO object assets (`configs/objects/materials.yaml`): nominal density, friction against a
rubber-like fingertip and Young's modulus. Read by `tacfind.assets.build` when it gives every point and collision
piece its part's values. The modulus and its log-scale `rigidity` are informational (the report's material table);
what a fingertip feels, and what the simulation and the target cloud use, is the per-part contact stiffness K5
(`tacfind/assets/rigidity.py`, `configs/objects/k5.yaml`).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
TABLE = REPO / "configs" / "objects" / "materials.yaml"


@dataclass(frozen=True)
class Material:
    """One row of the table; every value is (nominal, low, high) except `wall` (m)."""

    name: str
    density: tuple[float, float, float]     # kg/m^3
    friction: tuple[float, float, float]    # sliding, against a rubber-like fingertip
    stiffness: tuple[float, float, float]   # Pa
    rigidity: tuple[float, float, float]    # [0, 1], from stiffness (informational: the material's modulus scale)
    wall: float                             # m
    source: str


def rigidity(stiffness: np.ndarray | float, soft: float, rigid: float) -> np.ndarray:
    """Rigidity in [0, 1]: log10 stiffness mapped linearly from `soft` (0) to `rigid` (1) Pa, clipped.

    Args:
        stiffness: Young's modulus (or effective stiffness), Pa, any shape.
        soft, rigid: anchors of the map, Pa.

    Returns:
        Rigidity, same shape.
    """
    r = (np.log10(stiffness) - np.log10(soft)) / (np.log10(rigid) - np.log10(soft))
    return np.clip(r, 0.0, 1.0)


def load(path: Path = TABLE) -> dict[str, Material]:
    """The material table."""
    t = OmegaConf.to_container(OmegaConf.load(path))
    anchors = t["rigidity"]
    rows = {}
    for name, m in t["materials"].items():
        r = rigidity(np.asarray(m["stiffness"], float), anchors["soft"], anchors["rigid"])
        rows[name] = Material(name, tuple(m["density"]), tuple(m["friction"]), tuple(m["stiffness"]),
                              tuple(float(x) for x in r), float(m["wall"]), m["source"])
    return rows


RIGID_CONTACT = {"solref": (0.004, 1.0), "solimp": (0.9, 0.95, 0.001, 0.5, 2.0)}  # the scene's stiff preset


def contact(mat: Material) -> dict:
    """MuJoCo contact attributes of a piece of material `mat`: its friction (torsional / rolling as the YCB hulls)
    and the rigid contact preset; softness is set in the simulation per episode (`tacfind/envs/softness.py`).

    Returns:
        {friction: (sliding, torsional m, rolling m), solref: (timeconst s, dampratio), solimp: 5 values}.
    """
    mu = mat.friction[0]
    return {"friction": (mu, 0.01, 0.002), **RIGID_CONTACT}
