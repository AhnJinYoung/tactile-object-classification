"""Search starts beside an object (`start.beside`) for a 7-joint arm, whose hand has no home orientation (the G1).

`Beside` (beside.py) needs arm angles for any spot at a given hand orientation. Here that is one lattice for each of
`start.pose.count` / POSES_PER_HAND hand poses, drawn as the usual starts draw theirs (arm_starts.py: heading, pitch
and roll of the hand, aperture of the claw) and solved at start-up over the zone (`robots/poses.py`). The outline of
the hand is that of its own pose, so an episode that starts beside an object takes the pose's aperture too.
"""

import math

import mujoco
import numpy as np
import torch

from tacfind.envs.beside import SPOTS, Beside
from tacfind.envs.ik import height_range, lattice_q, lean_drift
from tacfind.robots.poses import hand_rotation, hull_points

POSES_PER_HAND = 128  # `start.pose.count` 8192: 64 hand poses
STEP = 0.05  # m: spacing of the lattices
CHUNK = 65536  # poses solved at once
POLISH = 2  # steps of the inverse kinematics from the interpolated arm angles


class BesideArm(Beside):
    """Args: env: as `Beside`, with `env.arm_starts` built.

    Attributes: rot: (L, 3, 3) rotation of the tcp in each hand pose, base frame. posture: (L, n_hand) its motors, rad.
    """

    hand_points = 96  # five separate fingers: a longer outline than the Sharpa hand's

    def __init__(self, env):
        pose, n, dev = env.cfg.start.pose, env.cfg.start.pose.count // POSES_PER_HAND, env.device
        gen = torch.Generator(dev).manual_seed(1)
        between = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=gen, device=dev)  # noqa: E731
        angles = [between(*(math.radians(a) for a in r)) for r in (pose.heading, pose.pitch, pose.roll)]
        self.rot = hand_rotation(*angles)
        claw = env.cfg.start.claw
        wide, narrow = (torch.tensor(q, device=dev) for q in (claw.wide, claw.narrow))
        hand = wide + between(*claw.aperture)[:, None] * (narrow - wide)
        self.posture = hand.clamp(env.q_lo[env.n_arm:], env.q_hi[env.n_arm:])
        self.wrist = torch.zeros(env.n, dtype=torch.long, device=dev)  # (N,) hand pose of the last draw
        super().__init__(env)

    def arm(self, pick: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Arm angles (N, n_arm), rad: those of the usual starts q with a share of starts beside an object of the bank
        states `pick` (N,) in their place (`use`)."""
        wrist = torch.randint(len(self.q), (len(q), SPOTS), generator=self.gen, device=q.device)
        spot, self.wrist = self.draw(pick, wrist)
        beside, solver = lattice_q(self.axes, self.q, spot, self.wrist), self.env.arm_starts.poses
        # the 5 cm lattice alone is 4 mm off (up to 9)
        beside = solver.ik.solve_pose(spot, self.rot[self.wrist], beside, solver.rest, POLISH)[0]
        return torch.where(self.use[:, None], beside, q)

    def hand(self, posture: torch.Tensor) -> torch.Tensor:
        """The usual start postures (N, n_hand), rad, with that of the drawn hand pose where `use` is set."""
        return torch.where(self.use[:, None], self.posture[self.wrist], posture)

    def _lattices(self) -> tuple[list, torch.Tensor, torch.Tensor]:
        """See `Beside._lattices`: L hand poses over the zone and every height a start can have."""
        env, dev, drift = self.env, self.env.device, lean_drift(self.env)
        (lo_h, hi_h), centre, half = height_range(env.cfg), env.cfg.zone.center, np.asarray(env.cfg.zone.size) / 2
        ends = [(c - h - d, c + h + d) for c, h, d in zip(centre, half, drift)]
        ends.append((env.table_z + env.cfg.start.clearance + lo_h - drift[2], env.arm_starts.top + hi_h + drift[2]))
        axes = [torch.linspace(a, b, math.ceil((b - a) / STEP) + 1, device=dev) for a, b in ends]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).flatten(0, 2)  # (G, 3)
        shape, solver = (len(self.rot), *(len(a) for a in axes)), env.arm_starts.poses
        p, rot = grid.repeat(shape[0], 1), self.rot.repeat_interleave(len(grid), 0)
        parts = [solver.solve(a, b) for a, b in zip(p.split(CHUNK), rot.split(CHUNK))]
        q, ok, clear = (torch.cat(v) for v in zip(*parts))
        ok &= ((q > env.q_lo[:env.n_arm]) & (q < env.q_hi[:env.n_arm])).all(1)
        clear = torch.where(ok, clear, -torch.inf).view(shape)
        q = q.view(*shape, -1)
        for k in (1, 2, 3):  # a cell clears what all its corners and its middle clear; -inf if one is out of reach
            clear = torch.minimum(clear.narrow(k, 0, shape[k] - 1), clear.narrow(k, 1, shape[k] - 1))
        middle = torch.stack(torch.meshgrid(*((a[1:] + a[:-1]) / 2 for a in axes), indexing="ij"), -1).flatten(0, 2)
        which = torch.arange(shape[0], device=dev).repeat_interleave(len(middle))
        middle = middle.repeat(shape[0], 1)
        between = lattice_q(axes, q, middle, which)
        at, turned, _ = solver.ik.forward(between)
        same = torch.einsum("nij,nij->n", turned, self.rot[which]) > 1 + 2 * math.cos(0.1)  # one branch of solutions
        good = same & ((at - middle).norm(dim=1) < 0.01)
        inner = torch.where(good, solver.clearance(between), -torch.inf).view(clear.shape)
        return axes, q, torch.minimum(clear, inner)

    def _hand(self) -> tuple[torch.Tensor, ...]:
        """See `Beside._hand`: of every hand pose, with the arm at a spot of its lattice that it reaches."""
        cell = self.clear.flatten(1).argmax(1)  # any reached cell: the outline is the same everywhere
        i = np.unravel_index(cell.cpu().numpy(), self.clear.shape[1:])
        arm = [self.q[k, a, b, c] for k, (a, b, c) in enumerate(zip(*i))]
        return self._outlines(list(zip(arm, self.posture.cpu().numpy())))

    @staticmethod
    def _lowest(m: mujoco.MjModel, d: mujoco.MjData, geoms: np.ndarray) -> float:
        """Height of the lowest point of the geoms' hulls, m, as in arm_starts.py."""
        return min(float((hull_points(m, g) @ d.xmat[m.geom_bodyid[g]].reshape(3, 3).T)[:, 2].min()
                         + d.xpos[m.geom_bodyid[g], 2]) for g in geoms)
