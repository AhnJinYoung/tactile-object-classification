"""Material table of the GSO object assets (`configs/objects/materials.yaml`): nominal density, friction against a
rubber-like fingertip, stiffness, and the two maps built on stiffness, rigidity in [0, 1] and the proposed MuJoCo
contact softness. Read by `tacfind.assets.build` when it gives every point and collision piece its part's values.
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
    rigidity: tuple[float, float, float]    # [0, 1], from stiffness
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


def load(path: Path = TABLE) -> tuple[dict[str, Material], dict]:
    """The material table and its `softness` map settings (plain dicts)."""
    t = OmegaConf.to_container(OmegaConf.load(path))
    anchors = t["rigidity"]
    rows = {}
    for name, m in t["materials"].items():
        r = rigidity(np.asarray(m["stiffness"], float), anchors["soft"], anchors["rigid"])
        rows[name] = Material(name, tuple(m["density"]), tuple(m["friction"]), tuple(m["stiffness"]),
                              tuple(float(x) for x in r), float(m["wall"]), m["source"])
    return rows, t["softness"]


def blend(r: float, ends: dict) -> float:
    """x(r) = soft^(1 - r) * rigid^r: geometric interpolation between the two ends of a softness setting."""
    return float(ends["soft"] ** (1 - r) * ends["rigid"] ** r)


def contact(mat: Material, softness: dict, soft: bool = True) -> dict:
    """MuJoCo contact attributes of a geom of material `mat`.

    Args:
        mat: the geom's material.
        softness: the table's `softness` settings.
        soft: True: solref / solimp from the rigidity (the proposal); False: the rigid end for every material.

    Returns:
        {friction: (sliding, torsional m, rolling m), solref: (timeconst s, dampratio), solimp: 5 values}.
    """
    r = mat.rigidity[0] if soft else 1.0
    mu, patch = mat.friction[0], blend(mat.rigidity[0], softness["patch"])
    return {"friction": (mu, mu * patch, mu * patch / 10), "solref": (blend(r, softness["timeconst"]), 1.0),
            "solimp": (0.9, 0.95, blend(r, softness["width"]), 0.5, 2.0)}
