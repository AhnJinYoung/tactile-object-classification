"""BrainCo Revo 2 hand as a MuJoCo spec: 11 joints driven by 6 motors, collision shapes that follow the real palm.

Source: BrainCo `revo2_description` 2.0.1 (URDF: geometry, masses, joint limits, efforts, mimic ratios), fetched by
`scripts/fetch_assets.py`. Hand base frame: z towards the fingers, x out of the palm, y towards the thumb (right hand).
Used by the G1 scene (`g1_revo2.py`) and the pressure points (`revo2_touch.py`).

BrainCo's collision mesh of the palm is one body whose convex hull (what MuJoCo collides) lies up to 12 mm above the
hollow of the palm, so an object would float over the palm's pressure points. `palm_tiles` cuts it into convex tiles.
"""

from itertools import combinations
from pathlib import Path

import mujoco
import numpy as np

from tacfind.envs.scene import HAND, OBJECT, ROBOT, STATIC

HAND_DIR = "revo2_description"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MOTORS = ("thumb_metacarpal", "thumb_proximal") + tuple(f"{f}_proximal" for f in FINGERS[1:])  # 6 per hand
EFFORT = dict(zip(MOTORS, (0.5, 1.1, 2.0, 2.0, 2.0, 2.0)))  # N m, joint limits of the URDF
SPEED = dict(zip(MOTORS, (2.6175, 2.5303, 2.2685, 2.2685, 2.2685, 2.2685)))  # rad/s, URDF; for the control step
TCP = (0.055, 0.0, 0.105)  # hand base frame, m: the grasp centre, in front of the palm between thumb and fingertips
FINGER = 16  # collision bit: outer finger links and pads against the palm of the same hand (0, 1, 2, 4, 8: scene.py)
TILE_Y = (-0.038, -0.024, -0.012, 0.0, 0.012, 0.024, 0.038)  # tile borders across the palm, m
TILE_Z = (0.0, 0.025, 0.050, 0.096)  # tile borders along the palm, m

# Assumptions (not published): servo stiffness (full torque at 0.1 rad lead), reflected motor inertia, joint damping, dry friction,
# rubber-like friction of the hand (the Sharpa pads' 1.0).
SERVO_LEAD, ARMATURE, DAMPING, FRICTION = 0.1, 5e-4, 0.02, 1.0
DRY_FRICTION = 0.03  # friction loss of a motor joint / its effort: small gear motors, hand-picked
SOLREF = {"rigid": (0.004, 1.0), "pad": (0.012, 1.0)}  # contact time constants, s: the env's `contact_stiff`
SKIN, DARK = (0.86, 0.87, 0.89, 1), (0.16, 0.17, 0.2, 1)
_STL = np.dtype([("normal", "<f4", 3), ("tri", "<f4", (3, 3)), ("attribute", "<u2")])


def motor_effort(joint: str) -> float:
    """Torque limit (N m) of a hand joint `hand/right_<motor>_joint` (`EFFORT`)."""
    return EFFORT[joint.removeprefix(f"{HAND}right_").removesuffix("_joint")]


def load_stl(path: Path) -> np.ndarray:
    """(T, 3, 3) triangles of a binary STL, m."""
    return np.fromfile(path, _STL, offset=84)["tri"].astype(float)


def palm_tiles(tri: np.ndarray, side: str) -> list[np.ndarray]:
    """Vertices (V, 3), m, of the palm mesh (T, 3, 3) inside each tile, on a 1 mm grid. Empty and flat tiles (no convex
    hull) are left out."""
    centre = tri.mean(1) * (1, 1 if side == "right" else -1, 1)
    cell = np.digitize(centre[:, 1], TILE_Y) * 10 + np.digitize(centre[:, 2], TILE_Z)
    tiles = [np.unique(tri[cell == c].reshape(-1, 3).round(3), axis=0) for c in np.unique(cell)]
    solid = [len(t) >= 12 and np.linalg.svd(t - t.mean(0), compute_uv=False)[-1] > 5e-4 * len(t) ** 0.5 for t in tiles]
    return [t for t, ok in zip(tiles, solid) if ok]


def hand_spec(root: Path, side: str) -> mujoco.MjSpec:
    """One hand: position servos on the 6 motors (`EFFORT`), the 5 mimic joints as joint equalities, a site
    `{side}_tcp`. `root` holds the fetched assets. Collision geoms: group 3; what is drawn: group 1."""
    folder = root / HAND_DIR / "meshes" / f"revo2_{side}_hand"
    text = (root / HAND_DIR / "urdf" / f"revo2_{side}_hand.urdf").read_text()
    base = f'<link name="{side}_hand_base_link">'  # under a root link: MuJoCo merges a URDF's root into the world
    text = text.replace(base, f'<link name="{side}_root"/><joint name="root" type="fixed"><parent link="{side}_root"/>'
                              f'<child link="{side}_hand_base_link"/></joint>{base}', 1)
    hand = mujoco.MjSpec.from_string(text)
    hand.meshdir, mesh_geom, off = str(folder), mujoco.mjtGeom.mjGEOM_MESH, dict(contype=0, conaffinity=0, density=0)
    for mesh in hand.meshes:
        mesh.file = Path(mesh.file).name  # "package://..." in the URDF
    for name in ("base", "thumb_proximal"):  # covers that BrainCo's collision meshes leave out
        hand.add_mesh(name=f"{side}_{name}_visual_link", file=f"{side}_{name}_visual_link.STL")
    palm, solid = hand.body(f"{side}_hand_base_link"), dict(
        friction=[FRICTION, 0.005, 1e-4], density=0, group=3, priority=2, conaffinity=STATIC | OBJECT)
    for geom in list(hand.geoms):
        link, pad = geom.parent, geom.meshname.endswith("touch_link")
        drawn = [geom.meshname] + [f"{side}_{x}_visual_link" for x in ("base", "thumb_proximal")
                                   if link.name in (f"{side}_{x}_link", f"{side}_hand_{x}_link")]
        for name in drawn:
            link.add_geom(type=mesh_geom, meshname=name, rgba=DARK if pad else SKIN, group=1, **off)
        if link.name != palm.name:  # collide with what is drawn: the covered thumb is wider than its collision mesh
            link.add_geom(name=link.name, type=mesh_geom, meshname=drawn[-1], **solid,
                          solref=SOLREF["pad" if pad else "rigid"],
                          contype=ROBOT | (FINGER if pad or "distal" in link.name else 0))
        hand.delete(geom)
    tiles = palm_tiles(load_stl(folder / f"{side}_base_link.STL"), side)
    for i, verts in enumerate(tiles + [load_stl(folder / f"{side}_base_visual_link.STL").reshape(-1, 3)]):
        hand.add_mesh(name=f"{side}_palm{i}", uservert=verts.ravel().tolist())
        palm.add_geom(name=f"{side}_palm{i}", type=mesh_geom, meshname=f"{side}_palm{i}", contype=ROBOT,
                      solref=SOLREF["rigid"], **solid | dict(conaffinity=STATIC | OBJECT | FINGER))
    for joint in hand.joints:
        joint.armature, joint.damping[0] = ARMATURE, DAMPING
    for motor, effort in EFFORT.items():
        name = f"{side}_{motor}_joint"
        act = hand.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        hand.joint(name).frictionloss = DRY_FRICTION * effort
        act.set_to_position(kp=effort / SERVO_LEAD, dampratio=1.0)
        act.forcelimited, act.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-effort, effort]
        act.ctrllimited, act.ctrlrange = mujoco.mjtLimited.mjLIMITED_TRUE, hand.joint(name).range
    for eq in hand.equalities:
        eq.solref[:2] = SOLREF["rigid"]
    palm.add_site(name=f"{side}_tcp", pos=np.multiply(TCP, (1, 1 if side == "right" else -1, 1)), group=4)
    return hand


def add_finger_pairs(spec: mujoco.MjSpec, side: str = "right") -> None:
    """Contacts between the links of different fingers (`spec`: the scene, hand names prefixed with `HAND`)."""
    links = [[f"{HAND}{side}_{f}_{x}_link" for x in ("proximal", "distal", "touch")] for f in FINGERS]
    for one, other in combinations(links, 2):
        for a in one:
            for b in other:
                spec.add_pair(geomname1=a, geomname2=b, condim=3, friction=[0.8, 0.8, 0.005, 1e-4, 1e-4],
                              solref=list(SOLREF["rigid"]))
