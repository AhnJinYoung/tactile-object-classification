"""MuJoCo spec of a Unitree G1 on a chair with two BrainCo Revo 2 hands, a table of variable height and YCB objects.

Setting only: no environment, no policy. World frame: x forward, y to the robot's left, z up, the floor at z = 0, the
origin under the pelvis; m, rad, N m. Legs, pelvis and left arm + hand never move: their joints are baked into the body
poses (`freeze`), and so are the three waist joints unless `Scene.waist_free`. What moves: 7 right arm joints, 11 right
hand joints driven by 6 motors, the objects.

Sources: G1 = MuJoCo Menagerie `unitree_g1/g1.xml`; hand = BrainCo `revo2_description` 2.0.1 (URDF: limits, efforts,
mimic ratios); pose of the hand on the wrist and the adapter plate = Unitree's own `g1_with_brainco_hand` URDF
(unitree_ros), whose hand base frame equals BrainCo's (same finger joint origins).
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from tacfind.envs.objects import LibObject
from tacfind.envs.scene import HAND, OBJECT, ROBOT, STATIC, add_object
from tacfind.envs.ycb import FRICTION, OBJECTS
from tacfind.robots.revo2 import DARK, MOTORS, add_finger_pairs, hand_spec

G1_XML = "mujoco_menagerie/unitree_g1/g1.xml"
ADAPTER_DIR = "unitree_ros/robots/g1_with_brainco_hand/meshes"
ARM = tuple(f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll",
                                        "wrist_pitch", "wrist_yaw"))
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
HAND_MOTORS = tuple(f"{HAND}right_{j}_joint" for j in MOTORS)

# Unitree's `*_base_joint` / `*_base2_joint`: hand base and adapter plate on `*_wrist_yaw_link` (xyz m; fixed-axis rpy).
MOUNT_POS, ADAPTER_POS, ADAPTER_MASS = (0.0591, 0.0, 0.0), (0.0415, 0.0, 0.0), 0.0228
MOUNT_RPY = {"right": (np.pi / 2, 0.0, np.pi / 2), "left": (-np.pi / 2, 0.0, -np.pi / 2)}
# Menagerie's wrist yaw link includes the rubber hand; without it (same URDF): mass kg, centre m, diagonal inertia
WRIST_LINK = (0.08457647, (0.022004, 0.000495, 0.000539), (4.93e-5, 5.97e-5, 3.93e-5))


SEATED = {"hip_pitch": -1.52, "hip_roll": 0.10, "hip_yaw": 0.0, "knee": 1.50, "ankle_pitch": 0.02, "ankle_roll": -0.10}
LEFT_ARM = dict(shoulder_pitch=0.10, shoulder_roll=0.28, shoulder_yaw=0.0, elbow=1.35, wrist_roll=0.0, wrist_pitch=0.0,
                wrist_yaw=0.0)  # hangs beside the chair, so that only the thighs limit how low the table can be
PREFIX = {"right": HAND, "left": "idle_hand/"}  # everything named `hand/` is the hand that feels and grasps
LEFT_HAND = 0.12  # flexion of the resting left hand, fraction of each motor's range
# right arm start, rad: palm down 11 cm above the highest usable table (0.85 m) and at least 6 cm from every lower one,
# so one start pose serves all heights and tells the policy nothing about the table
HOME = (-1.781, -1.414, 0.630, 0.204, 0.041, 0.170, 1.039)
HAND_HOME = (0.8, 0.1, 0.2, 0.2, 0.2, 0.2)  # right hand motors, rad: open, thumb beside the palm
CHAIR_GAP, SEAT_FRONT = 0.002, 0.20  # m: between the seat and the lowest point on it; x of the seat's front edge
WOOD, CHAIR = (0.72, 0.58, 0.43, 1), (0.33, 0.43, 0.55, 1)


@dataclass
class Scene:
    """What varies between scenes.

    Attributes:
        table_z: table top above the floor, m. edge_x: x of the edge nearest to the robot, m.
        table_size: depth (x), length (y), m. table_y: y of the table centre, m. thickness: of the top, m.
        waist_free: the three waist joints move (else fixed at 0).
        objects: YCB names; poses: their (x, y, z above the table top, w, x, y, z); None = not placed (origin poses).
    """

    table_z: float = 0.57
    edge_x: float = 0.20
    table_size: tuple[float, float] = (0.60, 1.10)
    table_y: float = 0.0
    thickness: float = 0.02
    waist_free: bool = False
    objects: tuple[str, ...] = ()
    poses: np.ndarray | None = None


def quat(rpy: tuple) -> np.ndarray:
    """(w, x, y, z) quaternion of fixed-axis roll, pitch, yaw (URDF convention), rad."""
    out = np.zeros(4)
    mujoco.mju_euler2Quat(out, np.asarray(rpy, float), "XYZ")
    return out


def freeze(spec: mujoco.MjSpec, pose: dict[str, float]) -> None:
    """Bake joint angles (rad) into the body poses and delete those joints with their actuators and equalities."""
    for name, q in pose.items():
        joint, turn, out = spec.joint(name), np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(turn, np.asarray(joint.axis, float), q)
        mujoco.mju_mulQuat(out, np.asarray(joint.parent.quat, float), turn)
        joint.parent.quat = out
        for item in [a for a in spec.actuators if a.target == name] + [
                e for e in spec.equalities if name in (e.name1, e.name2)]:
            spec.delete(item)
        spec.delete(joint)


def g1_spec(root: Path, waist_free: bool) -> mujoco.MjSpec:
    """The seated G1 with both hands, pelvis at the world origin (`build_spec` lifts it so that the feet stand)."""
    g1 = mujoco.MjSpec.from_file(str(root / G1_XML))
    for key in list(g1.keys):
        g1.delete(key)
    g1.delete(g1.joint("floating_base_joint"))
    g1.body("pelvis").pos = [0, 0, 0]
    for side in ("left", "right"):
        wrist = g1.body(f"{side}_wrist_yaw_link")
        g1.delete(next(g for g in wrist.geoms if g.meshname == f"{side}_rubber_hand"))
        mass, com, inertia = WRIST_LINK
        wrist.mass, wrist.ipos, wrist.iquat, wrist.inertia = mass, com, [1, 0, 0, 0], inertia
        g1.add_mesh(name=f"{side}_adapter", file=str((root / ADAPTER_DIR / f"{side}_base2_link.STL").resolve()))
        wrist.add_geom(name=f"{side}_adapter", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{side}_adapter",
                       pos=ADAPTER_POS, rgba=DARK, group=2, contype=0, conaffinity=0, mass=ADAPTER_MASS)
        g1.attach(hand_spec(root, side), frame=wrist.add_frame(pos=MOUNT_POS, quat=quat(MOUNT_RPY[side])),
                  prefix=PREFIX[side])
    sign = {"left": 1.0, "right": -1.0}  # roll and yaw joints mirror
    pose = {f"{s}_{j}_joint": q * (sign[s] if "roll" in j or "yaw" in j else 1.0)
            for s in sign for j, q in SEATED.items()} | {f"left_{j}_joint": q for j, q in LEFT_ARM.items()}
    pose |= {n: LEFT_HAND * g1.joint(n).range[1] for n in (f"{PREFIX['left']}left_{j}_joint" for j in MOTORS)}
    pose |= {e.name1: e.data[1] * pose[e.name2] for e in g1.equalities if e.name2 in pose}
    freeze(g1, pose | ({} if waist_free else dict.fromkeys(WAIST, 0.0)))
    return g1


def set_contacts(spec: mujoco.MjSpec, waist_free: bool) -> None:
    """Collision classes: the right arm and hand (ROBOT) touch everything that is not them: the frozen body parts, the
    chair and the table (STATIC) and the objects. Fingers also collide with each other (`add_finger_pairs`)."""
    moving = {b.name for b in [spec.body("right_shoulder_pitch_link")] + spec.body(
        "right_shoulder_pitch_link").find_all("body")}
    for geom in spec.geoms:
        if not (geom.contype or geom.conaffinity) or geom.parent.name.startswith(f"{HAND}right"):
            continue  # `hand_spec` has set the hand's
        robot = geom.parent.name in moving
        geom.contype, geom.conaffinity = (ROBOT, STATIC | OBJECT) if robot else (STATIC, ROBOT | OBJECT)
        geom.priority = 2 if robot else 0
    for link in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw"):  # joined to the torso: their hulls overlap it
        spec.add_exclude(bodyname1="torso_link", bodyname2=f"right_{link}_link")
    if waist_free:  # the torso, then moving, also collides with table, chair and thighs; not with its neighbour
        for geom in spec.body("torso_link").geoms:
            geom.contype = (STATIC | ROBOT) if geom.contype else 0
        spec.add_exclude(bodyname1="torso_link", bodyname2="pelvis")
    add_finger_pairs(spec)


def add_box(body, name: str, lo: np.ndarray | tuple, hi: np.ndarray | tuple, rgba: tuple, **more) -> None:
    """A static box between the corners lo and hi (3,), m, in the frame of `body`."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=(lo + hi) / 2, size=(hi - lo) / 2, rgba=rgba,
                  contype=STATIC, conaffinity=ROBOT | OBJECT, **more)


def add_chair(body, seat_z: float, floor_z: float = 0.0) -> None:
    """Chair (seat, back, legs) on `body` (origin above or at the point under the pelvis); `seat_z`: height of the seat's
    top above the floor, `floor_z`: the floor in the body frame, m."""
    boxes = {"seat": ((-0.22, -0.23, seat_z - 0.04), (SEAT_FRONT, 0.23, seat_z), CHAIR),
             "chair_back": ((-0.25, -0.20, seat_z + 0.12), (-0.22, 0.20, seat_z + 0.45), CHAIR)}
    for i, (x, y) in enumerate(((-0.24, -0.21), (-0.24, 0.21), (0.17, -0.21), (0.17, 0.21))):
        top = seat_z + 0.45 if x < 0 else seat_z - 0.04
        boxes[f"chair_leg{i}"] = (x - 0.015, y - 0.015, 0), (x + 0.015, y + 0.015, top), DARK
    for name, (lo, hi, rgba) in boxes.items():
        add_box(body, name, np.add(lo, (0, 0, floor_z)), np.add(hi, (0, 0, floor_z)), rgba)


def add_table(world, scene: Scene) -> None:
    """Floor and the table with four legs at its corners."""
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.9, 0.9, 0.9, 1],
                   contype=STATIC, conaffinity=ROBOT | OBJECT)
    (depth, length), x0, y0, z = scene.table_size, scene.edge_x, scene.table_y - scene.table_size[1] / 2, scene.table_z
    if z - scene.thickness < 0:
        raise ValueError(f"table top at {z} m is below the floor")
    add_box(world, "table", (x0, y0, z - scene.thickness), (x0 + depth, y0 + length, z), WOOD,
            friction=[0.4, 0.005, 1e-4])
    for i, (dx, dy) in enumerate(((0.03, 0.03), (0.03, length - 0.03), (depth - 0.03, 0.03),
                                  (depth - 0.03, length - 0.03))):
        add_box(world, f"table_leg{i}", (x0 + dx - 0.02, y0 + dy - 0.02, 0),
                (x0 + dx + 0.02, y0 + dy + 0.02, z - scene.thickness), WOOD)


def lowest(spec: mujoco.MjSpec, *bodies: str, max_x: float = np.inf) -> float:
    """Lowest z of the mesh vertices of `bodies` with x < `max_x` at the zero pose, m."""
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    v = np.vstack([world_verts(m, d, g) for b in bodies for g in range(m.ngeom)
                   if m.geom_bodyid[g] == m.body(b).id and m.geom_dataid[g] >= 0])
    return v[v[:, 0] < max_x, 2].min()


def world_verts(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> np.ndarray:
    """(V, 3) vertices of mesh geom g in the world frame, m."""
    k = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    return v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def library_object(name: str) -> LibObject:
    """A YCB object with its catalogue mass and friction (no surface cloud)."""
    mass, material, _ = OBJECTS[name]
    return LibObject(name, (), mass, np.zeros((0, 6)), name, material, FRICTION[material])


def sit(spec: mujoco.MjSpec) -> float:
    """Lift the seated robot so that its feet stand on z = 0; returns the height of the seat's top, m."""
    feet = [f"{s}_ankle_roll_link" for s in ("left", "right")]
    thighs = [f"{s}_hip_{j}_link" for s in ("left", "right") for j in ("yaw", "roll", "pitch")] + ["pelvis"]
    pelvis_z = -lowest(spec, *feet)
    spec.body("pelvis").pos = [0, 0, pelvis_z]
    return lowest(spec, *thighs, max_x=SEAT_FRONT) - CHAIR_GAP


def compensate_gravity(spec: mujoco.MjSpec, joints: tuple[str, ...] = ARM) -> None:
    """Every body weightless for its joints, as Unitree's controllers do with a feed-forward torque; on `joints` the
    compensation counts against the motor's limit."""
    for body in spec.bodies:
        body.gravcomp = 1.0
    for name in joints:
        joint, limit = spec.joint(name), next(a.forcerange for a in spec.actuators if a.target == name)
        joint.actgravcomp, joint.actfrclimited = True, mujoco.mjtLimited.mjLIMITED_TRUE
        joint.actfrcrange = limit


def build_spec(root: Path, scene: Scene) -> mujoco.MjSpec:
    """The whole scene (see the module docstring); `root` holds the fetched assets (`third_party/`)."""
    spec = g1_spec(root, scene.waist_free)
    spec.option.timestep, spec.option.integrator = 0.002, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0
    seat_z = sit(spec)
    compensate_gravity(spec, ARM + (WAIST if scene.waist_free else ()))
    set_contacts(spec, scene.waist_free)
    add_table(spec.worldbody, scene)
    add_chair(spec.worldbody, seat_z)
    for j, name in enumerate(scene.objects):
        add_object(spec, j, library_object(name), root, textured=True)
        if scene.poses is not None:
            body = spec.body(f"obj{j}")
            body.pos, body.quat = scene.poses[j, :3] + [0, 0, scene.table_z], scene.poses[j, 3:]
    return spec


def start(m: mujoco.MjModel, arm: tuple = HOME, hand: tuple = HAND_HOME) -> mujoco.MjData:
    """Data at a start pose: right arm (7,) and hand motors (6,) in rad, mimic joints consistent, servos holding it."""
    d = mujoco.MjData(m)
    names = ARM + HAND_MOTORS
    for name, q in zip(names, (*arm, *hand)):
        d.joint(name).qpos[0] = d.actuator(name).ctrl[0] = q
    for e in range(m.neq):
        follower, motor = m.eq_obj1id[e], m.eq_obj2id[e]
        d.qpos[m.jnt_qposadr[follower]] = m.eq_data[e, 1] * d.qpos[m.jnt_qposadr[motor]]
    mujoco.mj_forward(m, d)
    return d
