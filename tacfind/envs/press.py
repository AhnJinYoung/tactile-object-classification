"""Optional press reward of the collect task (softness experiment; `collect.press.w` = 0: off, the default).

Softness is felt by pressing: the joint torque rises with finger travel more slowly on a soft part than on a rigid
one, and the pad force builds over a longer travel. A brisk tap or an unbounded squeeze shows little of that and can
exceed the real hand's limits, so the term pays a slow, bounded press and hold: per step while some fingertip pad
pushes on an object resting on the table (not carried) with a raw normal force within `force` and the force changing
by at most `max_rate`, for at most `budget` s per episode.
"""

import torch


class Press:
    """Per-step press reward of every world.

    Args:
        env: the `BinEnv` (world count, device, control period). cfg: `collect.press` (w, force [lo, hi] N, max_rate
            N/s, budget s).
    """

    def __init__(self, env, cfg):
        self.w, self.lo, self.hi = float(cfg.w), float(cfg.force[0]), float(cfg.force[1])
        dt = env.cfg.timestep * env.cfg.substeps
        self.max_step = float(cfg.max_rate) * dt  # N per control step
        self.cap = max(1, round(cfg.budget / dt))
        self.prev = torch.zeros(env.n, 5, device=env.device)
        self.paid = torch.zeros(env.n, dtype=torch.long, device=env.device)

    def reset(self, mask: torch.Tensor) -> None:
        """Clear the worlds in `mask` (N,) at their episode start."""
        self.prev = torch.where(mask[:, None], 0.0, self.prev)
        self.paid = torch.where(mask, 0, self.paid)

    def __call__(self, raw: torch.Tensor, touch: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Args: raw (N, 5) unclipped pad force, N. touch (N, 5, K) pad k pushes on slot object. up (N, K) carried.
        Returns: (N,) reward of the step."""
        resting = (touch & ~up[:, None, :]).any(2)  # (N, 5) the pad is on an object that is not carried
        steady = (raw - self.prev).abs() <= self.max_step
        on = (resting & steady & (raw >= self.lo) & (raw <= self.hi)).any(1) & (self.paid < self.cap)
        self.prev, self.paid = raw.clone(), self.paid + on.long()
        return self.w * on.float()
