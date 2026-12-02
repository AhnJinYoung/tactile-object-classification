"""Whole-hand GRAB primitive (`env.hand.mode: grab`): one grip coordinate s in [0, 1] per world (0 open hand, 1 closed
fist) drives all five digits along a fixed synergy; each digit closes compliantly until the object stops it.

    command  the policy keeps its 28 joint-increment action (so earlier weights load): the grip rate is the mean of
             its flexion components (thumb CMC_FE, MCP_FE, IP; the four fingers' MCP_FE, PIP, DIP) x `rate`, i.e.
             a full +1 closes the hand in 1 / `rate` control steps; every other hand component is ignored
    desired  each joint's target lerp(open, closed, s): the four fingers flex at MCP, PIP and DIP toward the palm as
             one, the thumb flexes and opposes toward the palm and fingers at the same time
    blocked  a digit (thumb, index, middle, ring, pinky) whose contact force on objects exceeds `touch_force` (N), or
             whose joints lag the previous step's desired posture by more than `stall` rad in the closing direction
    squeeze  a blocked digit's targets lead its measured joints by at most `squeeze_lead` rad in the closing direction
             (joint servo torque kp x lead: the steady squeeze; digits not yet blocked keep closing, so the hand
             wraps the object); opening (s decreasing) is never limited
All tensors batched on the env device; no per-world Python.
"""

import torch

DIGITS = ((0, 1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20, 21))  # hand joints
FLEX = (0, 2, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 18, 20, 21)  # flexion components whose mean is the grip rate


class GrabHand:
    """Grip state and compliant targets of N hands.

    Args:
        cfg: `hand.grab` (open, closed (22 each), rate, touch_force, stall, squeeze_lead). n: worlds. device.
    """

    def __init__(self, cfg, n: int, device):
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        self.open, self.closed = t(cfg.open), t(cfg.closed)
        self.dir = torch.sign(self.closed - self.open)  # closing direction per joint
        self.rate, self.touch, self.stall, self.lead = cfg.rate, cfg.touch_force, cfg.stall, cfg.squeeze_lead
        self.digit = torch.zeros(22, dtype=torch.long, device=device)
        for k, joints in enumerate(DIGITS):
            self.digit[list(joints)] = k
        self.flex = torch.tensor(FLEX, device=device)
        self.s = torch.zeros(n, device=device)
        self.blocked = torch.zeros(n, 5, dtype=torch.bool, device=device)

    def reset(self, mask: torch.Tensor, s: float | torch.Tensor = 0.0) -> None:
        """Masked worlds (N,) start with grip `s` (open: 0)."""
        self.s = torch.where(mask, torch.as_tensor(s, device=self.s.device, dtype=self.s.dtype), self.s)
        self.blocked &= ~mask[:, None]

    def posture(self, s: torch.Tensor) -> torch.Tensor:
        """(N, 22) hand joint angles of grip s (N,)."""
        return self.open + s[:, None] * (self.closed - self.open)

    def __call__(self, hand_action: torch.Tensor, q: torch.Tensor, force: torch.Tensor) -> torch.Tensor:
        """Advance the grip and return the hand joint targets.

        Args:
            hand_action: (N, 22) the policy's hand joint increments in [-1, 1]. q: (N, 22) measured hand joints, rad.
            force: (N, 5) contact force of each digit on objects, N.
        Returns:
            (N, 22) hand joint targets, rad.
        """
        behind = self.dir * (self.posture(self.s) - q)  # lag behind the previous step's desired joints, rad
        lag = behind.new_zeros(q.shape[0], 5).scatter_reduce(1, self.digit.expand_as(q), behind, "amax")  # (N, 5)
        self.blocked = (force > self.touch) | (lag > self.stall)
        self.s = (self.s + self.rate * hand_action[:, self.flex].mean(1)).clamp(0, 1)
        desired = self.posture(self.s)
        ahead = self.dir * (desired - q)  # how far each joint still has to close, rad (< 0: opening)
        squeeze = q + self.dir * ahead.clamp(max=self.lead)  # at most `lead` past the measured joint
        return torch.where(self.blocked[:, self.digit], squeeze, desired)


def digit_forces(c: dict, digit_of_geom: torch.Tensor, obj_geom: torch.Tensor, n: int) -> torch.Tensor:
    """(N, 5) summed normal contact force of each digit's links on object geoms, N, from a contact list."""
    g, w, fn = c["geom"], c["world"], c["force"][:, 0].clamp(min=0) * c["valid"]
    out = torch.zeros(n * 5, device=fn.device)
    for a, b in ((0, 1), (1, 0)):
        dg = digit_of_geom[g[:, a]]
        hit = (dg >= 0) & obj_geom[g[:, b]]
        out.index_add_(0, w * 5 + dg.clamp(min=0), fn * hit)
    return out.view(n, 5)
