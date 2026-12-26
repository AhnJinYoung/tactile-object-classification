"""What the environment has to know about a robot: names of its joints, links and pads, sizes, motor limits.

`env.robot` picks one (`robot_of`); the scene, `BinEnv`, inverse kinematics, start bank, touch, reward and render code
read sizes and names from it instead of assuming one robot. In every scene the hand's elements carry the prefix `hand/`,
its fingers are named `_<finger>_` (thumb .. pinky), an idle second hand has another prefix, the robot's joints come first
and its fixed base body is `base`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco

from tacfind.envs.proprio import effort
from tacfind.envs.scene import ARM_JOINTS, FINGERS, HAND, robot_spec, torque_limit


@dataclass(frozen=True)
class Robot:
    """Names are those in the compiled scene.

    Attributes:
        spec: (env config node, asset directory) -> the robot as a MuJoCo spec with the fixed body `base`.
        arm_joints: the arm's joints in actuator order (the first actuators). n_hand: hand motors, the actuators after.
        arm_bodies: moving arm links, whose collision geoms must stay clear of the table.
        elbow: link that shows where the forearm lies (cameras). tcp: site of the grasp centre.
        hand_root: palm body (fixed to the last arm link). palm_geom: its largest collision geom.
        tips: per finger the links whose contacts count as fingertip contacts; the first one is the tip frame.
        pads: per finger the sensing pad's collision geom.
        limit: hand joint name -> real torque limit, N m. effort: hand joint name -> vendor's effort, N m.
        arm_limit: motor torque limits of the arm, N m. wrist_sensor: a force / torque sensor sits at the flange.
        palmar: finger -> direction (3,) in the palm frame that its links face at the zero pose; None: derived from the
            joint axes (distal = +x of every link).
        points: asset directory -> the hand's pressure points (`revo2_touch.touch_points`), fingers first; None: the
            fingertips measure forces (`tactile.py`).
    """

    name: str
    spec: Callable[[object, Path], mujoco.MjSpec]
    arm_joints: tuple[str, ...]
    n_hand: int
    arm_bodies: tuple[str, ...]
    elbow: str
    tcp: str
    hand_root: str
    palm_geom: str
    tips: tuple[tuple[str, ...], ...]
    pads: tuple[str, ...]
    limit: Callable[[str], float]
    effort: Callable[[str], float]
    arm_limit: tuple[float, ...]
    wrist_sensor: bool
    palmar: dict[str, tuple[float, float, float]] | None = None
    points: Callable[[Path], dict] | None = None

    @property
    def n_arm(self) -> int:
        """Arm joints."""
        return len(self.arm_joints)


UR10E_SHARPA = Robot(
    name="ur10e_sharpa", spec=robot_spec, arm_joints=ARM_JOINTS, n_hand=22,
    arm_bodies=("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"),
    elbow="forearm_link", tcp=f"{HAND}tcp", hand_root=f"{HAND}right_hand_C_MC", palm_geom=f"{HAND}right_hand_C_MC",
    tips=tuple((f"{HAND}right_{f}_DP",) for f in FINGERS), pads=tuple(f"{HAND}right_{f}_elastomer" for f in FINGERS),
    limit=torque_limit, effort=effort, arm_limit=(330.0, 330.0, 150.0, 56.0, 56.0, 56.0), wrist_sensor=True)


def robot_of(cfg) -> Robot:
    """The robot of an `env` config node (`robot`; configs from before the choice existed: the UR10e)."""
    name = getattr(cfg, "robot", UR10E_SHARPA.name)
    if name == UR10E_SHARPA.name:
        return UR10E_SHARPA
    from tacfind.robots.g1_env import G1_REVO2  # here: its modules import the env's, which import this one
    assert name == G1_REVO2.name, f"unknown robot {name}"
    return G1_REVO2
