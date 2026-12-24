"""Soft guidance towards human-like hands (`collect.posture`): a small penalty per step for clearly odd postures only.

Three parts, each 0 below its limit and at most 1 (`Posture.__call__`):
    gap       neighbouring fingers flexed very differently: the largest difference of MCP + PIP flexion between index-middle,
              middle-ring and ring-pinky above `max_gap` rad, 1 at twice that
    back      a finger bent backwards at its base: MCP flexion below `min_mcp` rad, 1 at the joint limit
    nonpalmar the hand pushes objects with the sides or backs of its links (`palmar.py`): N / `force`
Reward r/posture = `w` x their sum. With w = 0 nothing is paid and only the metrics are logged.
"""

import torch

from tacfind.control.coupling import ARM, FLEX

MCP, PIP = ([ARM + j for j in group] for group in FLEX[:2])  # index..pinky, in the env's joint order


def posture_parts(q: torch.Tensor, nonpalmar: torch.Tensor, mcp_lo: float, cfg) -> dict[str, torch.Tensor]:
    """The three parts, (N,) each in [0, 1].

    Args:
        q: (N, 28) joint angles, rad. nonpalmar: (N,) non-palmar force of the hand on objects, N.
        mcp_lo: lower limit of the fingers' MCP flexion, rad. cfg: `collect.posture`.
    """
    flexion = q[:, MCP] + q[:, PIP]  # (N, 4)
    gap = flexion.diff(dim=1).abs().amax(1)
    return {"gap": ((gap - cfg.max_gap) / cfg.max_gap).clamp(0, 1),
            "back": ((cfg.min_mcp - q[:, MCP].amin(1)) / (cfg.min_mcp - mcp_lo)).clamp(0, 1),
            "nonpalmar": (nonpalmar / cfg.force).clamp(0, 1)}


class Posture:
    """The penalty and its metrics. Args: env: the `BinEnv`. cfg: `collect.posture`."""

    def __init__(self, env, cfg):
        self.env, self.cfg, self.mcp_lo = env, cfg, float(env.q_lo[MCP[0]])

    def __call__(self, x: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Penalty (N,) and metrics (N,) of this step; x: `Palmar` forces (N, K), N. pose_odd_frac: any part over its
        limit (non-palmar: above `odd_force` N); nonpalmar_frac: share of all worlds' hand-object force (repeated)."""
        env, side = self.env, (x["total"] - x["palmar"]).clamp(min=0)  # (N, K)
        parts = posture_parts(env.sim.qpos[:, env.qadr], side.sum(1), self.mcp_lo, self.cfg)
        odd = (parts["gap"] > 0) | (parts["back"] > 0) | (side.sum(1) > self.cfg.odd_force)
        share = side.sum() / x["total"].sum().clamp(min=1e-6)
        return self.cfg.w * sum(parts.values()), {"m/pose_odd_frac": odd.float(),
                                                  "m/nonpalmar_frac": share.expand(env.n)}
