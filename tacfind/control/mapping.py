"""Hand-terms actions -> joint-target increments of the env (differentiable, batched): the policy's action space.

Sits between the structured policy (`networks/structured.py`) and `BinEnv.step`, whose interface stays (N, 28)
joint-target increments in units of the per-joint step. The policy's own action u (PPO's distribution is over u) is
    arm   task_space: a tcp twist, 3 linear (base frame, x `twist_step` m per control step) + 3 angular (tcp frame,
          x `rot_step` rad), mapped by the damped least-squares inverse Jacobian (`arm.py`) | else 6 joint units
    hand  synergy: k named synergies (22-vectors in joint units) + `residual_scale` x 22 per-joint residuals | else 22
Why the linear part in the base frame: up / down is the claw-machine axis (descend, lift) and the table plane is the
search plane, whatever the wrist does; why the angular part in the tcp frame: turning about the hand's own axes
(yaw about the fingers) is what changes a grasp, independent of where the hand is.
"""

import torch
from torch import Tensor


class ActionMap(torch.nn.Module):
    """Map u (B, dim) to joint-target increments (B, 28).

    Args:
        task_space: arm as a tcp twist (else joint units). synergy: hand as synergies + residual (else joint units).
        synergies: {name: 22 joint weights} (joint units; hand joint order of the env). residual_scale: scale of the
            per-joint residual. twist_step: m per unit of linear twist. rot_step: rad per unit of angular twist.
        arm_step: the env's arm joint step, rad per unit.
    """

    def __init__(self, task_space: bool, synergy: bool, synergies: dict, residual_scale: float, twist_step: float,
                 rot_step: float, arm_step: float):
        super().__init__()
        self.task_space, self.synergy, self.res = task_space, synergy, residual_scale
        self.names = list(synergies) if synergy else []
        rows = [list(v) for v in synergies.values()] if synergy else []
        basis = torch.tensor(rows, dtype=torch.float32).reshape(-1, 22).T.contiguous()  # contiguous: DDP broadcast
        assert basis.shape[0] == 22, "a synergy has 22 hand joint weights"
        self.register_buffer("basis", basis)  # (22, k)
        self.register_buffer("twist_scale", torch.tensor([twist_step] * 3 + [rot_step] * 3) / arm_step)
        self.dim = 6 + len(self.names) + 22

    def forward(self, u: Tensor, jinv: Tensor | None) -> Tensor:
        """Args: u (B, dim) policy action. jinv: (B, 6, 6) DLS inverse Jacobian (task_space only).
        Returns: (B, 28) joint-target increments in env units (not clipped: the env clamps to [-1, 1])."""
        arm = u[:, :6]
        if self.task_space:
            arm = torch.einsum("bij,bj->bi", jinv, arm * self.twist_scale)
        k = len(self.names)
        hand = u[:, 6 + k:]
        if self.synergy:
            hand = u[:, 6:6 + k] @ self.basis.T + self.res * hand
        return torch.cat([arm, hand], 1)
