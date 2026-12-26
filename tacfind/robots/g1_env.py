"""The seated G1 with the right Revo 2 Touch hand as the robot of `BinEnv` (`env.robot: g1_revo2`, description.py).

Env frame: the table top is z = 0, the robot is turned by 180 degrees about z against Unitree's frame, so it looks along
-x and the table lies at negative x as for the UR10e: x_env = -x_G1, y_env = -y_G1. The fixed body `base` is the pelvis; it
carries the robot and the chair, and `randomize.table_height` moves it. Table and floor stay in the world.
"""

from pathlib import Path

import mujoco

from tacfind.envs.scene import HAND
from tacfind.robots import g1_revo2, revo2
from tacfind.robots.description import Robot
from tacfind.robots.revo2_touch import touch_points

# Position gains (N m / rad) and damping (N m s / rad) of Unitree's own G1 arm control: xr_teleoperate (7e5026e),
# teleop/robot_control/robot_arm.py: kp_low / kd_low for shoulder and elbow, kp_wrist / kd_wrist for the wrist. It feeds
# the gravity torque forward (pin.rnea in robot_arm_ik.py), here `gravcomp`.
ARM_KP, ARM_KD = (80.0,) * 4 + (40.0,) * 3, (3.0,) * 4 + (1.5,) * 3
ARM_LIMIT = (25.0,) * 5 + (5.0,) * 2  # N m, Menagerie g1.xml
# Direction the links face at the zero pose, palm frame (x out of the palm, z to the fingers): the four fingers as the
# palm; the thumb at right angles to its flexion axis (0.972, 0, -0.235), on the side of its pad
PALMAR = dict.fromkeys(revo2.FINGERS[1:], (1.0, 0.0, 0.0)) | {"thumb": (0.235, 0.0, 0.972)}


def robot_spec(cfg, root: Path) -> mujoco.MjSpec:
    """The robot and its chair on the fixed body `base`, the soles `table.height` below the table top.

    Args:
        cfg: `env` config node (`table.height`: nominal table top above the floor, m; `hand_force_cap`: fraction of the
            hand motors' effort). root: directory of the fetched assets.
    """
    g1 = g1_revo2.g1_spec(root, waist_free=False)
    seat_z = g1_revo2.sit(g1)
    g1_revo2.compensate_gravity(g1)
    g1_revo2.set_contacts(g1, waist_free=False)
    for name, kp, kd in zip(g1_revo2.ARM, ARM_KP, ARM_KD):
        act = next(a for a in g1.actuators if a.target == name)
        act.gainprm[0], act.biasprm[1], act.biasprm[2] = kp, -kp, -kd
    for motor, limit in revo2.EFFORT.items():
        act = g1.actuator(f"{HAND}right_{motor}_joint")
        act.forcerange = [-cfg.hand_force_cap * limit, cfg.hand_force_cap * limit]
    base = g1.body("pelvis")
    g1_revo2.add_chair(base, seat_z, floor_z=-base.pos[2])
    base.name, base.quat = "base", [0, 0, 0, 1]
    base.pos = base.pos + [0, 0, cfg.table.top_z - cfg.table.height]
    return g1


G1_REVO2 = Robot(
    name="g1_revo2", spec=robot_spec, arm_joints=g1_revo2.ARM, n_hand=len(revo2.MOTORS),
    arm_bodies=tuple(f"{j.removesuffix('_joint')}_link" for j in g1_revo2.ARM),
    elbow="right_elbow_link", tcp=f"{HAND}right_tcp", hand_root=f"{HAND}right_hand_base_link",
    palm_geom=f"{HAND}right_palm18",
    tips=tuple((f"{HAND}right_{f}_touch_link", f"{HAND}right_{f}_distal_link") for f in revo2.FINGERS),
    pads=tuple(f"{HAND}right_{f}_touch_link" for f in revo2.FINGERS), limit=revo2.motor_effort, effort=revo2.motor_effort,
    arm_limit=ARM_LIMIT, wrist_sensor=False, palmar=PALMAR, points=touch_points)
