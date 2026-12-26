"""Batched inverse kinematics of the G1's right arm (optionally with the waist) on a torch device.

`ArmIK.solve`: grasp centre (`hand/right_tcp`) at a point with the palm facing a given direction, the turn about the palm
normal free (reach check, pictures). `ArmIK.solve_pose`: a full hand pose, the spare seventh joint kept near a preferred
arm posture (start poses and scripted grasps of the environment, `poses.py`).
"""

import mujoco
import numpy as np
import torch

from tacfind.robots.g1_revo2 import ARM, HAND_HOME, WAIST, start
from tacfind.robots.revo2 import HAND


def _rot(axis: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) rotations by q (N,) rad about a fixed unit axis (3,) (Rodrigues)."""
    x, y, z = axis
    k = torch.stack([0 * x, -z, y, z, 0 * x, -x, -y, x, 0 * x]).reshape(3, 3)
    return (torch.eye(3, device=q.device, dtype=q.dtype) + torch.sin(q)[:, None, None] * k
            + (1 - torch.cos(q))[:, None, None] * (k @ k))


class ArmIK:
    """Damped least squares over the serial chain pelvis - (waist) - arm - grasp centre.

    Args:
        m: compiled scene. waist: also use the three waist joints (the model must have them).
    Attributes:
        joints: names in the order of the joint vectors. lo, hi: limits kept `margin` inside the model's, rad.
    """

    def __init__(self, m: mujoco.MjModel, waist: bool, device: str = "cpu", margin: float = 0.05) -> None:
        t = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32, device=device)  # noqa: E731
        self.joints, self.device = (WAIST if waist else ()) + ARM, device
        site, mat = m.site(f"{HAND}right_tcp"), np.zeros(9)
        frames, body = [(site.pos, site.quat, None)], int(site.bodyid[0])
        while body:
            j = m.body_jntadr[body]
            frames.append((m.body_pos[body], m.body_quat[body], m.jnt_axis[j] if j >= 0 else None))
            body = m.body_parentid[body]
        self.chain = []  # (position, rotation, joint axis or None), from the world outwards
        for pos, quat, axis in reversed(frames):
            mujoco.mju_quat2Mat(mat, np.asarray(quat, float))
            self.chain.append((t(pos), t(mat.reshape(3, 3)), None if axis is None else t(axis)))
        self.lo, self.hi = (t([m.joint(j).range[k] for j in self.joints]) for k in (0, 1))
        self.lo, self.hi = self.lo + margin, self.hi - margin

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Grasp centre (N, 3) m, hand rotation (N, 3, 3) (x = palm normal, z = fingers) and the Jacobian (N, 6, J)."""
        n, k, axes, origins = len(q), 0, [], []
        p, r = torch.zeros(n, 3, device=self.device), torch.eye(3, device=self.device).expand(n, 3, 3)
        links = []
        for pos, rot, axis in self.chain:
            p, r = p + r @ pos, r @ rot
            if axis is not None:
                axes.append(r @ axis)
                origins.append(p)
                r, k = r @ _rot(axis, q[:, k]), k + 1
                links.append((p, r))
        self.links = links  # (position (N, 3), rotation (N, 3, 3)) of the body behind every joint at the last call
        w, o = torch.stack(axes, 2), torch.stack(origins, 2)
        return p, r, torch.cat([torch.cross(w, p[:, :, None] - o, dim=1), w], 1)

    def solve(self, goal: torch.Tensor, normal: torch.Tensor, q: torch.Tensor,
              iters: int = 120) -> tuple[torch.Tensor, torch.Tensor]:
        """From the starts q (N, J) towards goal (N, 3) m with the palm normal along `normal` (N, 3).

        Returns:
            (N, J) joint angles, rad; (N,) bool: within 3 mm and 2 degrees.
        """
        eye = 1e-3 * torch.eye(6, device=self.device)
        for i in range(iters + 1):
            p, r, jac = self.forward(q)
            n = r[:, :, 0]
            err = torch.cat([goal - p, 0.3 * torch.cross(n, normal, dim=1)], 1)  # 0.3 m weighs radians against metres
            if i == iters:
                aligned = (n * normal).sum(1) > np.cos(np.radians(2.0))
                return q, (err[:, :3].norm(dim=1) < 0.003) & aligned
            turn = torch.eye(3, device=self.device) - n[:, :, None] * n[:, None, :]  # the turn about n is free
            jac = torch.cat([jac[:, :3], 0.3 * turn @ jac[:, 3:]], 1)
            step = jac.mT @ torch.linalg.solve(jac @ jac.mT + eye, err.clamp(-0.08, 0.08)[:, :, None])
            q = torch.clamp(q + step[:, :, 0], self.lo, self.hi)

    def solve_pose(self, goal: torch.Tensor, rot: torch.Tensor, q: torch.Tensor, rest: torch.Tensor,
                   iters: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
        """From the starts q (N, J) towards goal (N, 3) m and hand rotation rot (N, 3, 3); joint motion that does not
        move the hand goes towards the posture `rest` (J,), rad.

        Returns:
            (N, J) joint angles, rad; (N,) bool: within 3 mm and 2 degrees.
        """
        eye6, eye = 1e-3 * torch.eye(6, device=self.device), torch.eye(len(self.joints), device=self.device)
        for i in range(iters + 1):
            p, r, jac = self.forward(q)
            turn = 0.5 * torch.cross(r, rot, dim=1).sum(2)  # sin(angle) x axis of the rotation still missing
            if i == iters:
                aligned = (torch.einsum("nij,nij->n", r, rot) - 1) / 2 > np.cos(np.radians(2.0))
                return q, ((goal - p).norm(dim=1) < 0.003) & aligned
            err = torch.cat([goal - p, 0.3 * turn], 1).clamp(-0.08, 0.08)  # 0.3 m weighs radians against metres
            jac = torch.cat([jac[:, :3], 0.3 * jac[:, 3:]], 1)
            pinv = jac.mT @ torch.linalg.inv(jac @ jac.mT + eye6)  # (N, J, 6)
            spare = (eye - pinv @ jac) @ (0.1 * (rest - q))[:, :, None]
            q = torch.clamp(q + (pinv @ err[:, :, None] + spare)[:, :, 0], self.lo, self.hi)


def arm_pose(m: mujoco.MjModel, goal: tuple, hand: tuple = HAND_HOME, normal: tuple = (0.0, 0.0, -1.0),
             heading: tuple = (0.95, 0.31), starts: int = 400) -> tuple[float, ...]:
    """A collision-free right arm pose (7,), rad, with the grasp centre at `goal`, m, the palm along `normal` and the
    fingers as near as possible to the horizontal direction `heading`; `hand`: motor angles used for the check."""
    ik, gen = ArmIK(m, waist=False), torch.Generator().manual_seed(0)
    n = torch.nn.functional.normalize(torch.tensor([normal] * starts, dtype=torch.float32), dim=1)
    q0 = ik.lo + torch.rand(starts, 7, generator=gen) * (ik.hi - ik.lo)
    q, ok = ik.solve(torch.tensor([goal] * starts, dtype=torch.float32), n, q0)
    fingers = ik.forward(q)[1][:, :2, 2]
    cost = 2 * (1 - fingers @ torch.tensor(heading)) + 0.1 * (q ** 2).sum(1) + 1e3 * ~ok
    for i in cost.argsort()[: int(ok.sum())].tolist():
        pose = tuple(q[i].double().tolist())
        if (start(m, pose, hand).contact.dist >= 0).all():
            return pose
    raise ValueError(f"no collision-free pose at {goal}")
