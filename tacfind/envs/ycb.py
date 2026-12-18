"""YCB object library: which objects, their measured masses, material classes and friction, and how to load them.

Meshes come from github.com/elpis-lab/YCB_Dataset (repo MIT; YCB models CC BY 4.0, ycbbenchmarks.com), fetched by
`scripts/fetch_assets.py`: Google 16k textured scans (`textured.obj` + `texture_map.png`, origin at the centre of the
oriented bounding box) and CoACD convex decompositions (<= 5 hulls of 32 faces each) for collision.

Sources of the numbers below:
  [M] mass: YCB object list (ycbbenchmarks.com/wp-content/uploads/2015/09/object-list-Sheet1.pdf), as copied into
      `scripts/ycb_mass.json` of the mesh repository. Lego masses are given per bag entry and look high for a single
      Duplo brick: marked estimate (E) in `MASS_NOTE`.
  [F] friction, object vs table (wood laminate): Engineering ToolBox, "Friction and friction coefficients for some
      common materials" (engineeringtoolbox.com/friction-coefficients-d_778.html), clean and dry. Ranges there:
      wood/wood 0.25-0.5, wood/clean metal 0.2-0.6, polystyrene/steel 0.3-0.35, nylon/steel 0.4, leather/wood 0.3-0.4,
      rubber/cardboard 0.5-0.8, rubber/dry concrete 0.6-0.85, paper/cast iron 0.2. No table gives plastic on wood or
      rubber on wood directly, so every class value is an estimate (E) inside or next to those ranges.
The object set is chosen by hand in the report's Objects tab, including heavy, long and non-rigid objects:
`OBJECTS` (split v1, 40 train / 16 zero-shot, the default) or `OBJECTS_V2` (split v2, 30 train / 15 zero-shot, the YCB
runs v29-v34), selected by `env.objects.split` (`SPLITS`). Every object is one rigid free body: the sponge (soft),
the chain (deformable), the padlock and the scissors (articulated) keep the shape of their scan; set parts (toy
airplane parts, one marble) carry an estimated mass (`MASS_NOTE`). `LIMITS` is only the size and mass guide the
gallery shows (`unused_reasons` applies it to explain why an object might be left out): longest extent <= 0.11 m (the
Sharpa pinch closes on ~2-9 cm), mass <= 0.2 kg, shortest extent >= 0.02 m, rigid single objects. Extents are those
of the scan's own axes (the YCB files are centred on their oriented bounding box).

`CATALOGUE` lists every object of the pinned mesh repository (78 of the 103 entries of the YCB download list,
ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/objects.json; the other 25 have no Google 16k scan). Masses of
catalogue objects come from the repository's `scripts/ycb_mass.json` (`catalogue_masses`).
"""

import json
from pathlib import Path

import mujoco
import numpy as np

MESH_DIR = "ycb/ycb"  # under third_party/

FRICTION = {"plastic": 0.35, "rubber": 0.7, "leather": 0.35, "metal": 0.4, "cardboard": 0.35,  # [F], all (E)
            "wood": 0.35, "glass": 0.4}  # wood: inside wood/wood 0.25-0.5; glass: no table entry (E)
LIMITS = {"longest_m": 0.11, "mass_kg": 0.2, "shortest_m": 0.02}

# name: (mass kg [M], material class, split). Split v1 (the default, runs up to v28), chosen by hand in the report's
# Objects tab: 40 train, 16 zero-shot.
OBJECTS = {
    "a_cups": (0.013, "plastic", "train"),
    "b_cups": (0.014, "plastic", "heldout"),
    "e_cups": (0.021, "plastic", "heldout"),
    "h_cups": (0.031, "plastic", "train"),
    "a_lego_duplo": (0.0372, "plastic", "train"),
    "c_lego_duplo": (0.0372, "plastic", "train"),
    "d_lego_duplo": (0.0372, "plastic", "heldout"),
    "e_lego_duplo": (0.0372, "plastic", "train"),
    "g_lego_duplo": (0.1488, "plastic", "heldout"),       # listed per bag entry (E)
    "apple": (0.068, "plastic", "train"),                 # YCB fruits are hollow plastic replicas
    "banana": (0.066, "plastic", "train"),
    "lemon": (0.029, "plastic", "train"),
    "orange": (0.047, "plastic", "heldout"),
    "peach": (0.033, "plastic", "heldout"),
    "pear": (0.049, "plastic", "train"),
    "plum": (0.025, "plastic", "heldout"),
    "strawberry": (0.018, "plastic", "train"),
    "golf_ball": (0.046, "plastic", "train"),
    "rubiks_cube": (0.094, "plastic", "train"),
    "dice": (0.0052, "plastic", "train"),
    "mug": (0.118, "plastic", "train"),
    "bowl": (0.147, "plastic", "train"),
    "plate": (0.279, "plastic", "train"),
    "pitcher_base": (0.178, "plastic", "train"),
    "bleach_cleanser": (1.131, "plastic", "train"),
    "mustard_bottle": (0.603, "plastic", "heldout"),
    "windex_bottle": (1.022, "plastic", "train"),
    "power_drill": (0.895, "plastic", "train"),
    "fork": (0.034, "plastic", "train"),
    "spoon": (0.03, "plastic", "heldout"),
    "spatula": (0.0515, "plastic", "train"),
    "large_marker": (0.0158, "plastic", "train"),
    "flat_screwdriver": (0.0984, "plastic", "train"),
    "phillips_screwdriver": (0.097, "plastic", "heldout"),
    "medium_clamp": (0.059, "plastic", "train"),
    "large_clamp": (0.125, "plastic", "train"),
    "tennis_ball": (0.058, "rubber", "train"),            # felt cover: rubber class (E)
    "baseball": (0.138, "leather", "heldout"),
    "tuna_fish_can": (0.171, "metal", "train"),
    "tomato_soup_can": (0.349, "metal", "train"),
    "master_chef_can": (0.414, "metal", "heldout"),
    "potted_meat_can": (0.37, "metal", "train"),
    "adjustable_wrench": (0.252, "metal", "train"),
    "hammer": (0.665, "metal", "train"),
    "skillet_lid": (0.652, "metal", "train"),
    "gelatin_box": (0.097, "cardboard", "heldout"),
    "pudding_box": (0.187, "cardboard", "train"),
    "cracker_box": (0.411, "cardboard", "heldout"),
    "sponge": (0.0062, "rubber", "train"),                # soft foam, simulated as one rigid body
    "chain": (0.1, "metal", "train"),                     # deformable chain, simulated as one rigid body
    "scissors": (0.082, "metal", "heldout"),              # articulated, simulated as one rigid body
    "padlock": (0.208, "metal", "train"),                 # articulated shackle, simulated as one rigid body
    "b_toy_airplane": (0.114, "plastic", "train"),        # part of a set: one rigid part, listed mass is the set's (E)
    "c_toy_airplane": (0.114, "plastic", "heldout"),      # part of a set: one rigid part, listed mass is the set's (E)
    "d_toy_airplane": (0.114, "plastic", "train"),        # part of a set: one rigid part, listed mass is the set's (E)
    "a_marbles": (0.001, "glass", "train"),               # one glass marble, mass estimate (E)
}
# Split v2 (`env.objects.split: v2`: the YCB runs v29-v34), chosen by hand in the report's Objects tab on 2026-12-18:
# 30 train, 15 zero-shot. Masses and materials as in OBJECTS; a_toy_airplane and nine_hole_peg_test are new ([M],
# material from CATALOGUE).
OBJECTS_V2 = {
    "a_cups": (0.013, "plastic", "train"),
    "e_lego_duplo": (0.0372, "plastic", "train"),
    "g_lego_duplo": (0.1488, "plastic", "heldout"),       # listed per bag entry (E)
    "apple": (0.068, "plastic", "train"),                 # YCB fruits are hollow plastic replicas
    "banana": (0.066, "plastic", "train"),
    "pear": (0.049, "plastic", "train"),
    "strawberry": (0.018, "plastic", "heldout"),
    "golf_ball": (0.046, "plastic", "train"),
    "rubiks_cube": (0.094, "plastic", "train"),
    "dice": (0.0052, "plastic", "train"),
    "mug": (0.118, "plastic", "train"),
    "bowl": (0.147, "plastic", "heldout"),
    "plate": (0.279, "plastic", "train"),
    "pitcher_base": (0.178, "plastic", "train"),
    "bleach_cleanser": (1.131, "plastic", "train"),
    "mustard_bottle": (0.603, "plastic", "heldout"),
    "windex_bottle": (1.022, "plastic", "train"),
    "power_drill": (0.895, "plastic", "train"),
    "spoon": (0.03, "plastic", "heldout"),
    "spatula": (0.0515, "plastic", "train"),
    "large_marker": (0.0158, "plastic", "heldout"),
    "flat_screwdriver": (0.0984, "plastic", "train"),
    "medium_clamp": (0.059, "plastic", "train"),
    "large_clamp": (0.125, "plastic", "train"),
    "baseball": (0.138, "leather", "heldout"),
    "tuna_fish_can": (0.171, "metal", "train"),
    "tomato_soup_can": (0.349, "metal", "train"),
    "master_chef_can": (0.414, "metal", "heldout"),
    "potted_meat_can": (0.37, "metal", "train"),
    "adjustable_wrench": (0.252, "metal", "train"),
    "hammer": (0.665, "metal", "train"),
    "skillet_lid": (0.652, "metal", "train"),
    "gelatin_box": (0.097, "cardboard", "heldout"),
    "pudding_box": (0.187, "cardboard", "heldout"),
    "cracker_box": (0.411, "cardboard", "heldout"),
    "sponge": (0.0062, "rubber", "train"),                # soft foam, simulated as one rigid body
    "chain": (0.1, "metal", "train"),                     # deformable chain, simulated as one rigid body
    "scissors": (0.082, "metal", "heldout"),              # articulated, simulated as one rigid body
    "padlock": (0.208, "metal", "train"),                 # articulated shackle, simulated as one rigid body
    "a_toy_airplane": (0.114, "plastic", "heldout"),      # part of a set: one rigid part, listed mass is the set's (E)
    "b_toy_airplane": (0.114, "plastic", "train"),        # part of a set: one rigid part, listed mass is the set's (E)
    "c_toy_airplane": (0.114, "plastic", "heldout"),      # part of a set: one rigid part, listed mass is the set's (E)
    "d_toy_airplane": (0.114, "plastic", "train"),        # part of a set: one rigid part, listed mass is the set's (E)
    "a_marbles": (0.001, "glass", "train"),               # one glass marble, mass estimate (E)
    "nine_hole_peg_test": (1.435, "wood", "heldout"),     # board with its pegs, simulated as one rigid body
}
SPLITS = {"v1": OBJECTS, "v2": OBJECTS_V2}  # `env.objects.split`; v1 by default so earlier runs reproduce
MASS_NOTE = {n: "E" for n in OBJECTS | OBJECTS_V2  # per bag / set / 1 g
             if "lego" in n or "toy_airplane" in n or "marbles" in n}
# Opt-in corrections (`env.objects.mass_fix`, off by default so earlier runs reproduce) of four catalogue masses that
# contradict their scans (physics-gap audit, runs/dev/physics_gap/audit): the marbles scan is a pile of marbles, not
# one; a toy airplane part is not the whole set; a Duplo brick is not the bag. Rough estimates from the scan's volume x
# the material's density (kg), to be replaced by weighed values. c_lego_duplo is the same brick as a_lego_duplo
# (64 x 32 x 24 mm). b_toy_airplane (141 x 140 x 57 mm) keeps the listed 0.114 kg.
MASS_FIX = {"a_marbles": 0.18, "c_toy_airplane": 0.02, "d_toy_airplane": 0.019, "a_lego_duplo": 0.017,
            "c_lego_duplo": 0.017}

# Every object of the mesh repository: name: (material class, kind). kind: rigid | soft (foam) | deformable (chain) |
# articulated (parts move freely when handled: blades, shackle) | set (a part whose listed mass is the whole set's, a
# scan of the whole set: a_colored_wood_blocks is the boxed pile, 14 x 14 x 17 cm at 10.8 g; or a board with pegs).
# Spring clamps are closed at rest and stay closed when grasped from outside: rigid.
_C = {
    "rigid": {
        "plastic": "a_cups b_cups c_cups d_cups e_cups f_cups g_cups h_cups i_cups j_cups a_lego_duplo b_lego_duplo "
                   "c_lego_duplo d_lego_duplo e_lego_duplo f_lego_duplo g_lego_duplo apple banana lemon orange peach "
                   "pear plum strawberry golf_ball rubiks_cube dice mug bowl plate pitcher_base bleach_cleanser "
                   "mustard_bottle windex_bottle power_drill fork spoon knife spatula large_marker flat_screwdriver "
                   "phillips_screwdriver medium_clamp large_clamp extra_large_clamp",
        "rubber": "racquetball tennis_ball",
        "leather": "baseball softball mini_soccer_ball",
        "metal": "tuna_fish_can tomato_soup_can master_chef_can potted_meat_can adjustable_wrench hammer skillet_lid",
        "cardboard": "gelatin_box pudding_box sugar_box cracker_box",
        "wood": "b_colored_wood_blocks wood_block",
    },
    "soft": {"rubber": "sponge foam_brick"},
    "deformable": {"metal": "chain"},
    "articulated": {"metal": "scissors padlock"},
    "set": {"plastic": "a_toy_airplane b_toy_airplane c_toy_airplane d_toy_airplane e_toy_airplane",
            "glass": "a_marbles b_marbles", "wood": "a_colored_wood_blocks nine_hole_peg_test"},
}
CATALOGUE = {n: (mat, kind) for kind, by_mat in _C.items() for mat, names in by_mat.items() for n in names.split()}
CATALOGUE_MASS_NOTE = {**MASS_NOTE, **{n: "E" for n in CATALOGUE if "lego" in n or "toy_airplane" in n},
                       "a_marbles": "E", "b_marbles": "E"}  # per bag / whole set / 1 g for a glass marble


def catalogue_masses(root: Path) -> dict[str, float]:
    """{name: mass kg} of the mesh repository (`scripts/ycb_mass.json`, the YCB object list's values)."""
    return json.loads((root / "ycb" / "scripts" / "ycb_mass.json").read_text())


def unused_reasons(name: str, mass: float, extents: list[float] | None) -> list[str]:
    """Where an object falls outside the size and mass guide (`LIMITS`, rigid single objects); [] when inside.

    Args:
        name: catalogue name.
        mass: kg.
        extents: (3,) scan-axis extents in m, or None when the mesh is missing or does not load.
    """
    kind, out = CATALOGUE[name][1], []
    if extents is None:
        return ["mesh missing or broken"]
    if kind != "rigid":
        out.append({"soft": "soft or deformable", "deformable": "soft or deformable", "articulated": "articulated",
                    "set": "part of a set"}[kind])
    if mass > LIMITS["mass_kg"]:
        out.append("too heavy")
    if max(extents) > LIMITS["longest_m"]:
        out.append("too long")
    if min(extents) < LIMITS["shortest_m"]:
        out.append("too small")
    return out


def load_mesh(root: Path, name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Visual mesh of one object in its file (= body) frame.

    Returns:
        vertices (V, 3) m, faces (F, 3) int, enclosed volume m^3 (MuJoCo's mesh volume; scans are closed surfaces).
    """
    spec = mujoco.MjSpec()
    spec.compiler.meshdir = str(root / MESH_DIR / name)
    spec.add_mesh(name="v", file="textured.obj")
    spec.worldbody.add_body().add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="v", density=1.0)
    m = spec.compile()
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[0])  # MuJoCo centres meshes at their centroid; undo it
    verts = m.mesh_vert[:m.mesh_vertnum[0]] @ rot.reshape(3, 3).T + m.geom_pos[0]
    return verts, m.mesh_face[:m.mesh_facenum[0]].copy(), float(m.body_mass[1])


def sample_mesh(verts: np.ndarray, faces: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Area-weighted surface samples (n, 6) float32: points (m) and outward unit face normals (scan winding)."""
    tri = verts[faces]  # (F, 3, 3)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    f = rng.choice(len(faces), n, p=area / area.sum())
    a, b = rng.uniform(size=(2, n))
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    pts = tri[f, 0] + a[:, None] * (tri[f, 1] - tri[f, 0]) + b[:, None] * (tri[f, 2] - tri[f, 0])
    return np.hstack([pts, cross[f] / area[f, None]]).astype(np.float32)
