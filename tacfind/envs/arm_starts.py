"""Search start poses of a robot whose hand cannot keep one orientation over the whole zone (the G1's 7-joint arm).

At construction the inverse kinematics (`robots/poses.py`) solves `start.pose.count` random hand poses over the zone (uniform
place, height and hand angles) and keeps those the arm reaches. Every episode start then draws a few of them and takes the
first that clears this episode's table and objects. Counterpart of the interpolated lattices of `ik.py` (UR10e).
"""

import math

import torch

from tacfind.envs.ik import height_range, lean_drift
from tacfind.robots.poses import ArmPoses, hand_hull, hand_rotation

TRIES = 32  # poses drawn per world and reset
MARGIN = 0.01  # m between the arm links and the table at a start


class ArmStarts:
    """Args: env: the `BinEnv` after its constants are set (config `start.pose`: angle ranges in degrees, highest tcp).

    Attributes:
        poses: the `ArmPoses` solver. q: (S, n_arm) rad. z: (S,) tcp height, base frame, m. below: (S,) tcp height above
        the hand's lowest point, m. clear: (S,) highest table top the arm clears, m.
    """

    def __init__(self, env):
        cfg, dev, n = env.cfg.start.pose, env.device, env.cfg.start.pose.count
        self.env, self.top = env, env.table_z + cfg.top
        edge = env.cfg.table.edge_x - math.copysign(lean_drift(env)[0], env.cfg.table.edge_x)  # nearest it can come
        self.poses = ArmPoses(env.mjm, env.robot, env.cfg.arm_home, edge, dev)
        gen = torch.Generator(dev).manual_seed(0)
        between = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=gen, device=dev)  # noqa: E731
        (lo_h, hi_h), (cx, cy), (sx, sy) = height_range(env.cfg), env.cfg.zone.center, env.cfg.zone.size
        p = torch.stack([between(cx - sx / 2, cx + sx / 2), between(cy - sy / 2, cy + sy / 2),
                         between(env.table_z + cfg.bottom + lo_h, self.top + hi_h)], 1)
        rot = hand_rotation(*(between(*(math.radians(a) for a in r)) for r in (cfg.heading, cfg.pitch, cfg.roll)))
        q, ok, clear = self.poses.solve(p, rot)
        ok &= ((q > env.q_lo[:env.n_arm]) & (q < env.q_hi[:env.n_arm])).all(1)
        claw = env.cfg.start.claw
        low = torch.einsum("ni,vi->nv", rot[:, 2], hand_hull(env, [claw.wide, claw.narrow])).amin(1)
        self.share = float(ok.float().mean())  # of the drawn poses that the arm reaches
        self.q, self.z, self.below, self.clear = q[ok], p[ok, 2], -low[ok], clear[ok]

    def draw(self, top: torch.Tensor, height: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """Arm angles (N, n_arm), rad: hand at least `start.clearance` above the tallest object, tcp below `self.top`.

        Args:
            top: (N,) highest point of the scene's objects above the table, m. height: (N,) highest point of the table
                top in the robot's base frame above the nominal one, m.
        """
        n = len(top)
        i = torch.randint(len(self.q), (n, TRIES), generator=gen, device=top.device)
        z = self.z[i] - height[:, None]  # tcp above this episode's table
        room = z - self.below[i] - (top + self.env.cfg.start.clearance)[:, None]
        free = (self.clear[i] > (self.env.table_z + height + MARGIN)[:, None]) & (z <= self.top)
        ok = free & (room >= 0)
        # the first pose that fits; a scene too tall for all of them: the highest one the arm holds
        pick = torch.where(ok.any(1), ok.float().argmax(1), torch.where(free, room, room - 10).argmax(1))
        return self.q[i[torch.arange(n, device=top.device), pick]]
