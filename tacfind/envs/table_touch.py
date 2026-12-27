"""Which pad contacts are probably the table: observation group `tip_table` (10 numbers).

Sits next to `LowPoint` (table_height.py) under `BinEnv._obs`. With `tactile_table` the pads feel the table, whose
height is random and never told; the lowest point the hand has reached this episode bounds it from above. A contact
there with an upward normal is probably the table, one clearly higher or from the side is an object. A real robot can
compute it: contact points and normals from the tactile reading, pad centres from forward kinematics, never which
object was touched or the table height. Only height differences enter, so the unknown table height does not matter.
"""

import math

import torch

RISE = 0.02  # m: unit of the rise in the observation
FLAT = 0.01  # m: a contact less than this above the reference can be the table ...
UPRIGHT = math.cos(math.radians(30))  # ... if its normal is within 30 deg of straight up


class TableTouch:
    """Observation `tip_table` = [flag, rise] per pad. State: the lowest height `ref` (N,) seen this episode over the
    contact points of touching pads and all pad centres, m, table frame. Args: env: the `BinEnv`."""

    def __init__(self, env):
        self.env, self.ref = env, torch.zeros(env.n, device=env.device)

    def __call__(self, r: dict, first: torch.Tensor) -> torch.Tensor:
        """Args: r: tactile reading (uses "point_base", "normal_base" (N, 5, 3) and "valid" (N, 5)). first: (N,) bool,
        the episode starts here. Returns (N, 10): flag (N, 5) in {0, 1}, 1 = probably the table; rise (N, 5) of the
        contact point above `ref`, m / 0.02, clamped to [0, 3]. Both 0 for a pad without contact."""
        valid, z = r["valid"], r["point_base"][..., 2]
        pads = self.env.sim.geom_xpos[:, self.env.tactile.pad_geom, 2]  # (N, 5)
        low = torch.minimum(pads, torch.where(valid, z, torch.inf)).amin(1)
        self.ref = torch.where(first, low, torch.minimum(self.ref, low))
        rise = z - self.ref[:, None]
        flag = valid & (rise < FLAT) & (r["normal_base"][..., 2] > UPRIGHT)
        return torch.cat([flag.float(), (rise / RISE).clamp(0.0, 3.0) * valid], 1)
