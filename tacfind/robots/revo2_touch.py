"""The 91 pressure points of the BrainCo Revo 2 Touch hand (piezoresistive version): 9 per finger and 46 on the palm.

Each point measures one scalar pressure (no shear, no proximity). Used by the G1 scene for pictures and, later, for the
simulated sensor. Points are given in the frame of the link they sit on, on the surface of BrainCo's own meshes.

Published: the number of points and their order on the flat maps (`FINGER_MAP`, `PALM_MAP`: BrainCo SDK
`python/gui/touch_panel_pressure.py`, MIT; 9 per finger also in the product manual V2.1, section 5.2).

ASSUMPTIONS (not published; replace them when BrainCo gives a drawing):
  A1 view      the flat maps are drawn looking onto the sensor of a right hand with the fingers up: so row 0 is at the
               tip (finger) or at the finger roots (palm), and palm column 0 is on the little-finger side
  A2 fingers   the 6 x 3 map fills the black pad (`*_touch_link` mesh) up to a margin `FINGER_MARGIN`
  A3 palm      the 11 x 9 map fills the rectangle `PALM_Y` x `PALM_Z` of the palm (spacing 6.5 x 5.2 mm)
  A4 normals   a point feels the pressure along the local surface normal
"""

from pathlib import Path

import numpy as np

from tacfind.robots.revo2 import FINGERS, HAND, HAND_DIR, load_stl

# (row, column) of point 1, 2, ... on the flat maps
FINGER_MAP = ((5, 0), (4, 1), (5, 2), (3, 0), (2, 1), (3, 2), (1, 0), (0, 1), (1, 2))
PALM_MAP = tuple([(0, c) for c in range(7)] + [(0, 8)] + [(1, c) for c in range(7)] + [(0, 7)]
                 + [(2, c) for c in range(6)] + [(1, 7)]
                 + [(r, c) for r, n in enumerate((5, 4, 3, 3, 2, 2, 2, 2), 3) for c in range(n)])
N_POINTS = 5 * len(FINGER_MAP) + len(PALM_MAP)  # 91

FINGER_MARGIN = (0.0025, 0.0028)  # A2: between the outer points and the pad's outline, (across, along) the finger, m
PALM_Y, PALM_Z = (-0.026, 0.026), (0.068, 0.016)  # A3: column 0 .. 8 and row 0 .. 10, hand base frame, m
# axes of each pad's own frame as columns (right on the flat map, up = towards the tip, outward normal)
_PAD = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)  # y right, z up, x out
_ROLL = 1.7145  # rad: the index pad's frame is turned about its normal (URDF), the other fingers' are not
_TURN = np.array([[1, 0, 0], [0, np.cos(_ROLL), np.sin(_ROLL)], [0, -np.sin(_ROLL), np.cos(_ROLL)]])
AXES = {"thumb": np.eye(3), "index": _TURN @ _PAD,
        "middle": _PAD, "ring": _PAD, "pinky": _PAD, "palm": _PAD}


def cast(tri: np.ndarray, origin: np.ndarray, ray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First hit of a ray with triangles (T, 3, 3): the point (3,) and the unit normal (3,) that faces the ray."""
    e1, e2, s = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], origin - tri[:, 0]
    p, q = np.cross(ray, e2), np.cross(s, e1)
    det = (e1 * p).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v, t = (s * p).sum(1) / det, q @ ray / det, (e2 * q).sum(1) / det
        hit = (np.abs(det) > 1e-14) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    if not hit.any():
        raise ValueError(f"no surface below {origin}")
    k = np.where(hit, t, np.inf).argmin()
    normal = np.cross(e1[k], e2[k])
    normal *= -np.sign(normal @ ray) / np.linalg.norm(normal)
    return origin + t[k] * ray, normal


def _project(tri: np.ndarray, axes: np.ndarray, right: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop map positions (P,) + (P,), m, along the inward normal onto the surface: points and normals, (P, 3) each."""
    hits = [cast(tri, axes @ [r, u, 0.1], -axes[:, 2]) for r, u in zip(right, up)]
    return tuple(np.array(x) for x in zip(*hits))


def touch_points(root: Path) -> dict[str, np.ndarray | list[str]]:
    """The right hand's points in the SDK's order: thumb, index, middle, ring, pinky (1..9 each), palm (1..46).

    Args:
        root: directory of the fetched assets (`third_party/`).
    Returns:
        link: 91 body names in the scene (a pad link, or the hand base for the palm).
        pos, normal: (91, 3) position (m) and outward unit normal in that link's frame.
        cell: (91, 2) int row and column on the flat map of its patch.
    """
    mesh = root / HAND_DIR / "meshes" / "revo2_right_hand"
    link, pos, normal = [], [], []
    rows, cols = np.array(FINGER_MAP).T
    for finger in FINGERS:
        tri, axes = load_stl(mesh / f"right_{finger}_touch_link.STL"), AXES[finger]
        flat = tri.reshape(-1, 3) @ axes  # vertices in (right, up, out)
        lo, hi = flat.min(0)[:2] + FINGER_MARGIN, flat.max(0)[:2] - FINGER_MARGIN
        p, n = _project(tri, axes, lo[0] + cols / 2 * (hi - lo)[0], hi[1] - rows / 5 * (hi - lo)[1])
        link, pos, normal = link + [f"{HAND}right_{finger}_touch_link"] * len(p), pos + [p], normal + [n]
    tri = load_stl(mesh / "right_base_link.STL")
    rows, cols = np.array(PALM_MAP).T
    p, n = _project(tri, AXES["palm"], PALM_Y[0] + cols / 8 * np.ptp(PALM_Y), PALM_Z[0] - rows / 10 * np.ptp(PALM_Z))
    return dict(link=link + [f"{HAND}right_hand_base_link"] * len(p), pos=np.vstack(pos + [p]),
                normal=np.vstack(normal + [n]), cell=np.array(FINGER_MAP * 5 + PALM_MAP))
