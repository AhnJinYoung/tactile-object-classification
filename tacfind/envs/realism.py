"""What a real robot does differently from the simulated one (`randomize.real`), drawn per world and episode.

Sits under `BinEnv`, for any robot: joint numbers come from the model, the hand's motors are those named `HAND` + ...
  - commands reach the motors, and joint readings the policy, 0 or 1 control step late;
  - a joint reading is off by a constant (encoder zero, gear play) plus noise. The motor's own servo reads the same
    encoder, so the commanded angle is off by the same constant: `q_target` and the reading live in the encoder's
    coordinates, the simulated joint gets q_target - offset. What the robot computes from its angles (tcp pose, pad
    heights) carries the resulting error, to first order in the angle error;
  - a motor torque reading (from the motor current) has a gain error and noise;
  - servo stiffness and damping, hand motor strength, joint friction and armature differ per joint;
  - the table is smoother or rougher.
The robot's lean, turn and shift against the table are in `table_height.py` (same config node). Nothing here touches the
contacts that rewards and labels are made of, and the policy is told none of it. Not adapted to the drawn values on
purpose, as the real controller does not know them either: `BinEnv.comply_lead` (torque limit / nominal kp, so its force
limit varies with the stiffness factor) and the constraint weights MuJoCo derives from the armature.
"""

import mujoco
import numpy as np
import torch

from tacfind.envs.delay import DelayLine, draw_steps
from tacfind.envs.ik import lean_range
from tacfind.envs.scene import HAND

SMALL_LEAN = 0.8  # x the largest lean per axis: half of the draws tilt the robot less than this (square / circle area)


def real_cfg(cfg):
    """The `randomize.real` node of an env config if it is switched on, else None."""
    real = getattr(cfg.randomize, "real", None)
    return real if real is not None and real.enabled and cfg.randomize.enabled else None


def split(name: str, second: torch.Tensor, done: torch.Tensor, success: torch.Tensor) -> dict:
    """Episodes that ended (N,) and succeeded (N,), counted apart for worlds with `second` (N,) False and True: the
    logger turns them into rollout/success_search_{name}0 and _{name}1."""
    out = {}
    for k, sel in enumerate((~second, second)):
        out |= {f"c/ep_search_{name}{k}": (done & sel).float(), f"c/succ_search_{name}{k}": (success & sel).float()}
    return out


class Realism:
    """Per-world differences (N, ...) between the simulated and a real robot.

    Args:
        env: the `BinEnv` after its constants, tactile sensor and (if any) `tables` are set.
    """

    def __init__(self, env):
        self.env, self.cfg, m, dev = env, real_cfg(env.cfg), env.mjm, env.device
        assert env.tables or not any(lean_range(env.cfg)), "lean, turn and shift need randomize.table_height"
        self.gen = torch.Generator(dev).manual_seed(env.gen.initial_seed() + 15485863)  # the other draws stay the same
        t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)  # noqa: E731
        n, nu, c = env.n, m.nu, self.cfg
        self.hand = t([m.actuator(a).name.startswith(HAND) for a in range(nu)], torch.bool)  # (nu,) hand motors
        self.nominal = {f: t(getattr(m, f)) for f in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange",
                                                      "dof_damping", "dof_frictionloss", "dof_armature")}
        joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]  # the robot's
        self.dof = t(m.jnt_dofadr[joints], torch.long)
        self._kinematics(joints, t)
        both = lambda pair: torch.where(self.hand, pair[1], pair[0])  # noqa: E731  [arm, hand] -> (nu,)
        self.q_offset, self.q_noise, self.qd_noise = both(c.q_offset), both(c.q_noise), both(c.qd_noise)
        self.offset = torch.zeros(n, nu, device=dev)  # rad: reading - joint angle
        self.tau_gain = torch.ones(n, nu, device=dev)  # torque reading / true motor torque
        self.tau_noise = c.tau_noise * t(m.actuator_forcerange[:, 1])  # (nu,) N m; 0 for a motor without a limit
        self.table_grip = torch.ones(n, device=dev)  # factor on the friction between objects and the table
        self.command_delay, self.read_delay = (torch.zeros(n, dtype=torch.long, device=dev) for _ in range(2))
        self.commands = DelayLine(n, nu, c.command_delay[1], dev)
        self.readings = DelayLine(n, 3 * nu + 12 * len(self.point_body), c.read_delay[1], dev)
        self.ctrl = torch.zeros(n, nu, device=dev)  # what the motors get, rad
        self.q = torch.zeros(n, nu, device=dev)  # last joint reading, rad: the controller limits its targets with it

    def _kinematics(self, joints: list[int], t) -> None:
        """Which joint moves which point (tcp, pads), and which motor moves which joint (followers: equality ratio)."""
        env, m = self.env, self.env.mjm
        self.joint_body, self.axis, self.anchor = t(m.jnt_bodyid[joints], torch.long), t(m.jnt_axis[joints]), t(
            m.jnt_pos[joints])
        gear = np.zeros((len(joints), m.nu))
        for a, j in enumerate(m.actuator_trnid[:, 0]):
            gear[joints.index(j), a] = 1.0
        for e in np.flatnonzero(m.eq_type == mujoco.mjtEq.mjEQ_JOINT):
            follower, leader = m.eq_obj1id[e], m.eq_obj2id[e]
            gear[joints.index(follower)] = m.eq_data[e, 1] * gear[joints.index(leader)]
        self.gear = t(gear)  # (J, nu)
        body = [m.site_bodyid[env.tcp_site], *m.geom_bodyid[env.tactile.pad_geom.cpu().numpy()]]
        chain = np.zeros((len(body), len(joints)))
        for p, b in enumerate(body):
            while b > 0:
                chain[p] += m.jnt_bodyid[joints] == b
                b = m.body_parentid[b]
        self.point_body, self.chain = body, t(chain)  # (1 + pads, J)

    def draw(self, mask: torch.Tensor) -> None:
        """New differences for the worlds in `mask` (N,), before their start state is set."""
        env, c, n, gen, dev = self.env, self.cfg, self.env.n, self.gen, self.env.device
        nu, nv, w = len(self.hand), len(self.dof), mask[:, None]
        rand = lambda *s: torch.rand(n, *s, generator=gen, device=dev)  # noqa: E731
        span = lambda lim, *s: lim[0] + (lim[1] - lim[0]) * rand(*s)  # noqa: E731
        self.command_delay = torch.where(mask, draw_steps(c.command_delay, n, gen, dev), self.command_delay)
        self.read_delay = torch.where(mask, draw_steps(c.read_delay, n, gen, dev), self.read_delay)
        self.offset = torch.where(w, (2 * rand(nu) - 1) * self.q_offset, self.offset)
        self.tau_gain = torch.where(w, span(c.tau_gain, nu), self.tau_gain)
        self.table_grip = torch.where(mask, span(c.table_friction) / env.cfg.table.friction, self.table_grip)
        new = {k: v.expand(n, *v.shape).clone() for k, v in self.nominal.items()}
        stiff = span(c.stiffness, nu)
        new["actuator_gainprm"][:, :, 0] *= stiff  # servo torque = kp (target - q) - kv qd: kp sits in both
        new["actuator_biasprm"][:, :, 1] *= stiff
        new["actuator_biasprm"][:, :, 2] *= span(c.damping, nu)
        new["actuator_forcerange"] *= torch.where(self.hand, span(c.strength, nu), 1.0)[..., None]
        new["dof_damping"][:, self.dof] *= span(c.damping, nv)
        new["dof_frictionloss"][:, self.dof] *= span(c.joint_friction, nv)
        new["dof_armature"][:, self.dof] *= span(c.armature, nv)
        for name, value in new.items():
            env.sim.set_model(mask, name, value)

    def start(self, mask: torch.Tensor, q_target: torch.Tensor) -> torch.Tensor:
        """First command (N, nu), rad, of the worlds in `mask` (N,): no earlier command is under way. Returns the motor
        targets of all worlds (unmasked: unchanged)."""
        self.commands.fill(mask, q_target)
        self.ctrl = torch.where(mask[:, None], q_target - self.offset, self.ctrl)
        return self.ctrl

    def send(self, q_target: torch.Tensor) -> torch.Tensor:
        """This step's command (N, nu), rad (encoder coordinates) -> the angles the motors now steer to (N, nu)."""
        self.ctrl = self.commands.push(q_target, self.command_delay) - self.offset
        return self.ctrl

    def measure(self, true: dict, first: torch.Tensor) -> dict:
        """What the robot reports. `true` / result: `BinEnv._proprio`; first (N,) bool: no earlier reading exists."""
        n, gen, dev = self.env.n, self.gen, self.env.device
        noise = lambda std: std * torch.randn(n, len(self.hand), generator=gen, device=dev)  # noqa: E731
        dq = self.offset + noise(self.q_noise)
        points = torch.cat([true["tcp"][:, None], true["pads"]], 1)
        rot = torch.cat([true["rot"][:, None], true["pad_rot"]], 1)  # (N, 1 + pads, 3, 3)
        move, turn = self.displace(dq, points)
        rot = rot + torch.cross(turn[..., None].expand_as(rot), rot, dim=2)
        tau = self.tau_gain * true["tau"] + noise(self.tau_noise)
        parts = [true["q"] + dq, true["qd"] + noise(self.qd_noise), tau, rot, points + move]
        self.readings.fill(first, flat := torch.cat([x.flatten(1) for x in parts], 1))
        out = self.readings.push(flat, self.read_delay).split([x[0].numel() for x in parts], 1)
        self.q, rot, points = out[0], out[3].view_as(rot), out[4].view_as(points)
        return {"q": self.q, "qd": out[1], "tau": out[2], "rot": rot[:, 0], "tcp": points[:, 0],
                "pads": points[:, 1:], "pad_rot": rot[:, 1:]}

    def displace(self, dq: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward kinematics with angles off by dq (N, nu) rad: shift (m) and rotation vector (rad), (N, 1 + pads, 3)
        each, world frame, of the `points` (N, 1 + pads, 3) (tcp, then pads), to first order."""
        sim = self.env.sim
        rot, pos = sim.xmat[:, self.joint_body], sim.xpos[:, self.joint_body]
        spin = torch.einsum("njab,jb->nja", rot, self.axis) * (dq @ self.gear.T)[..., None]  # (N, J, 3) rad
        anchor = pos + torch.einsum("njab,jb->nja", rot, self.anchor)
        turn = torch.einsum("pj,nja->npa", self.chain, spin)
        shift = torch.cross(turn, points, dim=-1) - torch.einsum("pj,nja->npa", self.chain,
                                                                  torch.cross(spin, anchor, dim=-1))
        return shift, turn

    def counts(self, done: torch.Tensor, success: torch.Tensor) -> dict:
        """Search-start episodes that ended (N,) and succeeded (N,), apart by delay (0 / 1) and lean (small / large)."""
        out = split("command_delay", self.command_delay > 0, done, success) | split(
            "read_delay", self.read_delay > 0, done, success)
        if lean := lean_range(self.env.cfg)[0]:
            out |= split("lean", self.env.tables.tilt > SMALL_LEAN * lean, done, success)
        return out
