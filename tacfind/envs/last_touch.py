"""Where the hand last felt an object, from its own sensors: observation group `last_touch` (5 numbers).

Sits next to `TableTouch` (table_touch.py) under `BinEnv._obs`, which updates it once per step; the hand code's wider
corrections (`hand.code.corr_touch`) ask it for recent contacts. The env decides which contacts count (not those that
are probably the table) and hands over points and tcp pose as the robot measures them, all in its base frame. A real
robot can compute it: contact points from the tactile reading, the tcp pose from forward kinematics.
"""

import torch

REACH = 0.1  # m: unit of the vector in the observation
MEMORY = 3.0  # s: age at which the observation saturates


class LastTouch:
    """State: `point` (N, 3) base frame, m; `age` (N,) steps since; `seen` (N,) bool, any contact this episode.
    Args: env: the `BinEnv` (size, device, control period)."""

    def __init__(self, env):
        self.dt = env.cfg.timestep * env.cfg.substeps
        self.point = torch.zeros(env.n, 3, device=env.device)
        self.age = torch.zeros(env.n, dtype=torch.long, device=env.device)
        self.seen = torch.zeros(env.n, dtype=torch.bool, device=env.device)

    def update(self, points: torch.Tensor, on: torch.Tensor, first: torch.Tensor) -> None:
        """Take one reading, once per step.

        Args:
            points: (N, 5, 3) contact points, base frame, m. on: (N, 5) bool, the pad feels an object.
            first: (N,) bool, the episode starts here: older contacts are forgotten.
        """
        now, keep = on.any(1), ~first
        mean = torch.where(on[..., None], points, 0.0).sum(1) / on.sum(1).clamp(min=1)[:, None]
        old = torch.where(first[:, None], 0.0, self.point)
        self.point = torch.where(now[:, None], mean, old)
        self.age = torch.where(now | first, 0, self.age + 1)
        self.seen = now | (self.seen & keep)

    def recent(self, window: float) -> torch.Tensor:
        """(N,) bool: an object was felt at most `window` s ago."""
        return self.seen & (self.age * self.dt <= window + 1e-6)  # 1e-6: a window of whole steps includes its last one

    def obs(self, tcp: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
        """(N, 5): seen; vector from the tcp to the point, tcp frame, / 0.1 m, within [-3, 3]; age / 3 s, at most 1. All
        0 when nothing was felt yet. tcp: (N, 3) its position, m, and rot: (N, 3, 3) its rotation, base frame."""
        v = torch.einsum("nji,nj->ni", rot, self.point - tcp) / REACH
        age = (self.age * self.dt / MEMORY).clamp(max=1)
        return torch.cat([torch.ones_like(v[:, :1]), v.clamp(-3, 3), age[:, None]], 1) * self.seen[:, None]
