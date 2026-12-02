"""Tight-grasp terms of the collect task (`collect.py`, `collect.clamp` / `collect.shake`): the fingertip-pad clamp and
the shake test of a carried object.

Clamp: an object is clamped when two fingertip PADS push on it from opposing sides: their outward object normals
(tactile readings, `Tactile.read` "normal_base": pad-only contacts, the sensing elastomer, not the phalanx sides)
are at least `angle` deg apart, and (with `thumb`) one of the two is the thumb pad. Pads of adjacent fingers face
the same way, so a wedge between the sides of index and middle is never a clamp; the claw needs the thumb. Why not
`grab.py`'s opposed mode: it counts every contact of a distal phalanx (nail and side hull included), so the
finger-side wedge would pass as opposed.
Shake: while an object is carried at least `min_height` above the table, a force pulse of random direction and
magnitude uniform in `scale` x the object's weight acts on its body for one control step every `period` s
(`xfrc_applied`, per world, on the env device); nothing acts on objects that are not carried that high.
"""

import math

import torch


def pad_clamp(touch: torch.Tensor, normal: torch.Tensor, angle_deg: float, thumb: bool) -> torch.Tensor:
    """(N, K) bool: object k is clamped between fingertip pads.

    Args:
        touch: (N, 5, K) bool, pad i pushes on object k (thumb first). normal: (N, 5, 3) outward object normal at each
            pad, base frame. angle_deg: least angle between the two pads' normals, deg. thumb: one pad must be the
            thumb's.
    """
    u = torch.nn.functional.normalize(normal, dim=-1)
    apart = torch.einsum("nai,nbi->nab", u, u) <= math.cos(math.radians(angle_deg))  # (N, 5, 5)
    if thumb:
        apart = apart & (torch.arange(5, device=u.device) == 0)[:, None]  # pairs (thumb, other pad) only
    both = touch[:, :, None, :] & touch[:, None, :, :]  # (N, 5, 5, K): both pads on object k
    return (both & apart[..., None]).flatten(1, 2).any(1)


class Shake:
    """Force pulses on carried objects.

    Args:
        env: the `BinEnv` (sim, object bodies, randomised masses, gravity, control period). cfg: `collect.shake`.
    """

    def __init__(self, env, cfg):
        self.env, self.lo, self.hi, self.min_h = env, cfg.scale[0], cfg.scale[1], cfg.min_height
        self.period = max(1, round(cfg.period / (env.cfg.timestep * env.cfg.substeps)))
        self.force = torch.zeros(env.n, env.k, 3, device=env.device)  # (N, K, 3) this step's pulse, N

    def __call__(self, carried: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
        """Set the next step's pulses into `env.xfrc_shake` and return their magnitude per world (N,), N.

        Args:
            carried: (N, K) bool objects carried (the lift condition). height: (N, K) lowest point above the table, m.
        """
        env = self.env
        on = carried & (height >= self.min_h) & (env.t % self.period == 0)[:, None]
        rows, body = torch.arange(env.n, device=env.device)[:, None], env.obj_body[env.active]
        weight = env.randomizer.mass[rows, body] * float(env.gravity.norm())  # (N, K), N
        u = torch.rand(env.n, env.k, generator=env.gen, device=env.device)
        mag = (self.lo + (self.hi - self.lo) * u) * weight
        direction = torch.nn.functional.normalize(torch.randn(env.n, env.k, 3, generator=env.gen, device=env.device),
                                                  dim=-1)
        self.force = direction * (mag * on)[..., None]
        env.xfrc_shake.zero_()
        env.xfrc_shake[rows.expand_as(body), body, :3] = self.force
        return self.force.norm(dim=-1).amax(1)
