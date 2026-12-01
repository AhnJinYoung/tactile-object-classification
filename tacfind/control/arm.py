"""Arm Jacobian at the tcp from the simulator's body poses, and its damped least-squares inverse (torch, batched).

Called by `BinEnv._obs` when `env.task_space` is on: the inverse is part of the observation the policy maps its tcp
twist with (`mapping.py`). On the real robot the same matrix comes from the UR kinematics: no privileged state.
Rows of the twist: linear velocity in the base frame (m), then angular velocity in the tcp frame (rad); see
`mapping.py` for why.
"""

import mujoco
import numpy as np
import torch


class ArmJacobian:
    """Geometric Jacobian of the tcp site with respect to the 6 arm joints (all hinges).

    Args:
        model: the scene model. joint_ids: the 6 arm joint ids. site: tcp site id. device: torch device.
    """

    def __init__(self, model: mujoco.MjModel, joint_ids: list[int], site: int, device):
        t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)  # noqa: E731
        assert all(model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in joint_ids)
        self.body = t([model.jnt_bodyid[j] for j in joint_ids], torch.long)
        self.axis, self.pos = t(model.jnt_axis[joint_ids]), t(model.jnt_pos[joint_ids])  # body frame
        self.site = site

    def __call__(self, sim) -> torch.Tensor:
        """(N, 6, 6) Jacobian: rows linear (base frame, m/rad) then angular (tcp frame, rad/rad)."""
        rot, p = sim.xmat[:, self.body], sim.xpos[:, self.body]  # (N, 6, 3, 3), (N, 6, 3)
        axis = torch.einsum("njab,jb->nja", rot, self.axis)
        anchor = p + torch.einsum("njab,jb->nja", rot, self.pos)
        tcp, tcp_rot = sim.site_xpos[:, self.site], sim.site_xmat[:, self.site]
        lin = torch.cross(axis, tcp[:, None] - anchor, dim=-1)  # (N, 6, 3)
        ang = torch.einsum("nba,njb->nja", tcp_rot, axis)  # tcp frame
        return torch.cat([lin, ang], -1).transpose(1, 2)


def dls_inverse(jac: torch.Tensor, damping: float) -> torch.Tensor:
    """Damped least-squares inverse J^T (J J^T + damping^2 I)^-1 of (N, 6, 6) Jacobians (stays finite near
    singularities)."""
    eye = torch.eye(jac.shape[1], device=jac.device, dtype=jac.dtype)
    a = jac @ jac.transpose(1, 2) + damping ** 2 * eye
    return jac.transpose(1, 2) @ torch.linalg.solve_ex(a, eye.expand_as(a))[0]  # _ex: no error check, no host sync
