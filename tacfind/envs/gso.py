"""GSO object library (`env.objects.set: gso67`): the 67 Google Scanned Objects of `gso67.yaml` with the physics the
asset build (`tacfind.assets`) gave them, read from `<objects.gso_dir>/<name>/` (`cloud.npz`, `object.xml`, and for
rendering `visual.obj` + `texture.png`) and `<objects.gso_dir>/summary.json` (mass ranges).

Sits beside `ycb.py` under `objects.build_library`; `scene.py` turns each object's `GsoBody` into a slot body.
Frames: a scan's origin is the centre of its bottom; the library object's body frame is the scan frame moved to the
centre of the scan's axis-aligned bounding box (as YCB scans are centred on their box), so the bounding sphere that
spawning uses (`BinEnv._drop`) is tight. Pieces, cloud and inertial are all given in that body frame.

Physics per object: up to 64 convex CoACD pieces, each with its part's material friction (sliding coefficient against
a rubber-like fingertip, `configs/objects/materials.yaml`); explicit mass, centre of mass and full inertia from the
part model (different density per part). Softness (`objects.softness`, off by default): off = every piece rigid as
the YCB hulls (torsional / rolling friction 0.01 / 0.002 m as YCB, contact time constant from the scene's contact
preset); on = the asset build's proposed map (solref / solimp and torsional / rolling from each part's rigidity).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from tacfind.assets import materials, mjcf

DEFINITION = Path(__file__).with_name("gso67.yaml")
MATERIALS = Path(__file__).resolve().parents[2] / "configs" / "objects" / "materials.yaml"
RIGID_SPIN = (0.01, 0.002)  # torsional, rolling friction (m) of a rigid piece: the YCB objects' values (scene.py)


@dataclass(frozen=True)
class GsoBody:
    """What the scene needs of one GSO object, body frame (m, kg, kg m^2).

    Attributes:
        pieces: P convex pieces, (k, 3) vertices each.
        friction: (P, 3) sliding, torsional (m), rolling (m) friction per piece.
        friction_range: (P, 2) material range [lo, hi] of each piece's sliding friction.
        solref: (P, 2) and solimp: (P, 5) contact softness per piece; None = rigid (the scene's contact preset).
        mass: kg; mass_range: (2,) kg; com: (3,) m; inertia: (6,) full inertia about the com (xx yy zz xy xz yz).
        offset: (3,) scan-frame position of the body origin (the scan's box centre), m.
        visual: scan mesh file ("" when absent: physics-only copies of the assets); texture: its image ("" absent).
    """

    pieces: tuple
    friction: np.ndarray
    friction_range: np.ndarray
    solref: np.ndarray | None
    solimp: np.ndarray | None
    mass: float
    mass_range: np.ndarray
    com: np.ndarray
    inertia: np.ndarray
    offset: np.ndarray
    visual: str = ""
    texture: str = ""


def names(path: Path = DEFINITION) -> list[str]:
    """The 67 object names in definition order (= library order)."""
    return [o["name"] for o in yaml.safe_load(path.read_text())["objects"]]


def labels(path: Path = DEFINITION) -> dict[str, str]:
    """Plain display name (`label`) of each object name, e.g. "Coffee maker" (video captions)."""
    return {o["name"]: o["label"] for o in yaml.safe_load(path.read_text())["objects"]}


def split_names(split: str, path: Path = DEFINITION) -> list[str]:
    """Names of the "train" or "heldout" (zero-shot) objects of the lockfile block `split` of the definition."""
    block = yaml.safe_load(path.read_text())["split"]
    return block["train" if split == "train" else "zero_shot"]


def load_body(folder: Path, mass_range_g: list[float], soft: bool) -> tuple[GsoBody, np.ndarray, np.ndarray]:
    """One object's physics and surface samples from its build folder.

    Args:
        folder: `<gso_dir>/<name>/` with object.xml and cloud.npz.
        mass_range_g: [lo, hi] g of the asset build's summary.
        soft: use the proposed per-part softness (else rigid pieces).

    Returns:
        (body, xyz (M, 3) and normals (M, 3) of the area-uniform scan samples in the body frame).
    """
    spec = mjcf.load_spec(folder / "object.xml")
    cloud = np.load(folder / "cloud.npz")
    xyz = cloud["xyz"].astype(np.float64)
    offset = (xyz.min(0) + xyz.max(0)) / 2
    table, _ = materials.load(MATERIALS)
    mat_of_part = dict(zip(cloud["part_names"].tolist(), cloud["part_materials"].tolist()))
    geoms = [g for g in spec.geoms if g.name.startswith("piece")]
    pieces = tuple(np.asarray(spec.mesh(g.meshname).uservert).reshape(-1, 3) - offset for g in geoms)
    fr = np.array([g.friction for g in geoms], float)
    if not soft:
        fr[:, 1:] = RIGID_SPIN
    rng = np.array([table[mat_of_part[g.name.split("_", 1)[1]]].friction[1:] for g in geoms], float)
    b = spec.bodies[1]
    body = GsoBody(pieces, fr, rng, np.array([g.solref for g in geoms]) if soft else None,
                   np.array([g.solimp for g in geoms]) if soft else None, float(b.mass),
                   np.asarray(mass_range_g, float) / 1e3, np.asarray(b.ipos, float) - offset,
                   np.asarray(b.fullinertia, float), offset,
                   *(str(folder / f) if (folder / f).is_file() else "" for f in mjcf.VISUAL))
    return body, xyz - offset, cloud["normal"].astype(np.float64)


def library(cfg, repo: Path) -> list[tuple[str, GsoBody, np.ndarray]]:
    """[(name, body, cloud (n_points, 6) float32)] of every object in definition order. The target cloud is a seeded
    random subset of the build's area-uniform scan samples: the same distribution as a YCB cloud (`ycb.sample_mesh`).

    Args:
        cfg: `env.objects` (gso_dir relative to the repository root, seed, n_points, softness).
        repo: repository root.
    """
    root = (repo / cfg.gso_dir).resolve()
    summary = {e["name"]: e for e in json.loads((root / "summary.json").read_text())}
    rng, out = np.random.default_rng(cfg.seed), []
    for name in names():
        body, xyz, nrm = load_body(root / name, summary[name]["mass_range_g"], bool(getattr(cfg, "softness", False)))
        pick = rng.choice(len(xyz), cfg.n_points, replace=False)
        out.append((name, body, np.hstack([xyz[pick], nrm[pick]]).astype(np.float32)))
    return out
