"""Which pad contacts are probably the table: observation group `tip_table` (10 numbers).

Sits next to `LowPoint` (table_height.py) under `BinEnv._obs`. With `tactile_table` the pads feel the table, whose
height is random and never told; the lowest point the hand has reached this episode bounds it from above. A contact
there with an upward normal is probably the table, one clearly higher or from the side is an object. A real robot can
compute it: contact points and normals from the tactile reading, pad centres from forward kinematics, never which
object was touched or the table height. Only height differences enter, so the unknown table height does not matter.

A hand with pressure points (Revo 2 Touch) has no contact normal: there the height alone decides (`sensed`). Measured on
the G1 with all reading errors, delays and the lean, scripted hand sweeping over the table: 1 cm marks 82 % of the table
contacts and 7 % of the object contacts once the table was felt, 49 % before (the first contact is always the lowest
point); 2 cm: 92, 40 and 72 %. The lean alone (heights in the robot's own frame tilt) costs 1 % of the table contacts.
The palm has no mark: 3 % of the table contacts, 2 cm or more above the lowest point in a quarter of them.
"""

import math

import torch

RISE = 0.02  # m: unit of the rise in the observation
FLAT = 0.01  # m: a contact less than this above the reference can be the table ...
UPRIGHT = math.cos(math.radians(30))  # ... if its normal is within 30 deg of straight up


class TableTouch:
    """Observation `tip_table` = [flag, rise] per pad. State: the lowest height `ref` (N,) seen this episode over the
    contact points of touching pads and all pad centres, m, table frame (`sensed`: the robot's base frame).
    Args: env: the `BinEnv`."""

    def __init__(self, env):
        self.env, self.ref = env, torch.zeros(env.n, device=env.device)

    def __call__(self, r: dict, first: torch.Tensor) -> torch.Tensor:
        """Args: r: tactile reading (uses "point_base", "normal_base" (N, 5, 3) and "valid" (N, 5)). first: (N,) bool,
        the episode starts here. Returns (N, 10): flag (N, 5) in {0, 1}, 1 = probably the table; rise (N, 5) of the
        contact point above `ref`, m / 0.02, clamped to [0, 3]. Both 0 for a pad without contact."""
        pads = self.env.sim.geom_xpos[:, self.env.tactile.pad_geom, 2]  # (N, 5)
        return self._mark(r["valid"], r["point_base"][..., 2], pads, r["normal_base"][..., 2] > UPRIGHT, first)

    def sensed(self, points: torch.Tensor, felt: torch.Tensor, pads: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
        """The same (N, 10) from what a hand with pressure points and its joint readings report, errors and delays
        included. It has no contact normal, so the height alone decides.

        Args:
            points, felt: `PressureTouch.points()`: centre of pressure first, m, base frame (N, 5, 7); (N, 5) bool.
            pads: (N, 5, 3) pad centres by the joint readings, world frame, m. first: as above.
        """
        return self._mark(felt, points[..., 2], self.env.to_base(pads)[..., 2], True, first)

    def _mark(self, valid: torch.Tensor, z: torch.Tensor, pads: torch.Tensor, upright: torch.Tensor | bool,
              first: torch.Tensor) -> torch.Tensor:
        """Heights of the contacts z and pad centres pads (N, 5), m, in one frame -> the observation."""
        low = torch.minimum(pads, torch.where(valid, z, torch.inf)).amin(1)
        self.ref = torch.where(first, low, torch.minimum(self.ref, low))
        rise = z - self.ref[:, None]
        flag = valid & (rise < FLAT) & upright
        return torch.cat([flag.float(), (rise / RISE).clamp(0.0, 3.0) * valid], 1)
