"""Novelty of touch within an episode, for the collect task (`collect.py`): which surface points of each object a pad
has felt, which objects were touched, and which cells of the table zone a fingertip has visited.

All state is per world on the env device and cleared at episode start. A pad feels a surface point when its
force-weighted contact point on that object (`Tactile.read` "slot_point") lies within `coverage.radius` of the point
(the object's surface cloud, first `novel_points` points: a random subset). A fingertip visits a table cell when the
pad centre is lower than `cell_height` above the table top inside that cell of a `cell_size` grid over the object
zone: the pads report no table contact (`tactile.py` keeps pad-object contacts only), so height stands in for it.
"""

import math

import torch


class Novelty:
    """Per-episode touched points, objects and table cells of every world.

    Args:
        env: the `BinEnv` (sim, slots, clouds, pads, config `coverage.radius`, `zone`, `collect`).
    """

    def __init__(self, env):
        c, n, dev = env.cfg.collect, env.n, env.device
        self.env, self.radius = env, env.cfg.coverage.radius
        self.p = min(getattr(c, "novel_points", 128), env.clouds.shape[1])
        self.cap = getattr(c, "novel_cap", None)  # share of an object's points: beyond it no pay
        self.thumb_scale = getattr(c, "thumb_point_scale", 1.0)  # a point first felt by the thumb pad counts this much
        self.cell, self.cell_h = getattr(c, "cell_size", 0.05), getattr(c, "cell_height", 0.02)
        size = torch.tensor(env.cfg.zone.size, device=dev) + 0.1  # the zone plus 5 cm around it
        self.size, self.lo = size, torch.tensor(env.cfg.zone.center, device=dev) - size / 2
        self.ncell = [math.ceil(float(s) / self.cell) for s in size]
        self.seen = torch.zeros(n, env.k, self.p, dtype=torch.bool, device=dev)  # (N, K, P) surface points felt
        self.touched = torch.zeros(n, env.k, dtype=torch.bool, device=dev)  # (N, K) objects touched
        self.cells = torch.zeros(n, self.ncell[0] * self.ncell[1], dtype=torch.bool, device=dev)

    def reset(self, mask: torch.Tensor) -> None:
        """Clear the worlds in `mask` (N,) at their episode start."""
        self.seen &= ~mask[:, None, None]
        self.touched &= ~mask[:, None]
        self.cells &= ~mask[:, None]

    def __call__(self, r: dict) -> dict:
        """Update with the reading of the step just taken.

        Returns:
            (N,) tensors: "new_points" surface points felt for the first time (x `thumb_point_scale` when the thumb pad
            is among the pads that felt it; an object with a share of `novel_cap` felt adds none), "new_objects" objects
            touched for the first time, "new_cells" table cells visited for the first time, "coverage" mean fraction of
            points felt per touched object, "objects" objects touched so far.
        """
        env, sim, n = self.env, self.env.sim, self.env.n
        touch = (r["slot_force"] > 0).transpose(1, 2) & env.slot_valid[..., None]  # (N, K, 5)
        rows, body = torch.arange(n, device=env.device)[:, None], env.obj_body[env.active]
        pos, mat = sim.xpos[rows, body], sim.xmat[rows, body]  # (N, K, 3), (N, K, 3, 3)
        p_obj = torch.einsum("nkji,nkpj->nkpi", mat, r["slot_point"].transpose(1, 2) - pos[:, :, None])  # (N,K,5,3)
        cloud = env.clouds[env.lib_of(env.active), :self.p, :3]  # (N, K, P, 3) object frame
        near = torch.cdist(p_obj.flatten(0, 1), cloud.flatten(0, 1)) < self.radius  # (N*K, 5, P)
        near = (near & touch.flatten(0, 1)[..., None]).view(n, env.k, 5, self.p)
        thumb, near = near[:, :, 0], near.any(2)
        new = ~self.seen
        if self.cap is not None:
            new = new & (self.seen.float().mean(2, keepdim=True) < self.cap)
        new_points = (near & new).sum((1, 2)) + (self.thumb_scale - 1) * (thumb & new).sum((1, 2))
        self.seen |= near
        first = touch.any(2) & ~self.touched
        self.touched |= first
        pad = sim.geom_xpos[:, env.tactile.pad_geom]  # (N, 5, 3)
        ij = ((pad[..., :2] - self.lo) / self.cell).floor().long()
        ok = (pad[..., 2] < env.table_z + self.cell_h) & (ij >= 0).all(-1) & (ij[..., 0] < self.ncell[0]) & (
            ij[..., 1] < self.ncell[1])
        idx = torch.where(ok, ij[..., 0] * self.ncell[1] + ij[..., 1], 0)
        visit = torch.zeros(self.cells.shape, dtype=torch.long, device=idx.device).scatter_add_(1, idx, ok.long()) > 0
        new_cells = (visit & ~self.cells).sum(1)
        self.cells |= visit
        frac = self.seen.float().mean(2)
        coverage = (frac * self.touched).sum(1) / self.touched.sum(1).clamp(min=1)
        return {"new_points": new_points, "new_objects": first.sum(1), "new_cells": new_cells, "coverage": coverage,
                "objects": self.touched.sum(1)}

    def away(self, height: float) -> torch.Tensor:
        """(N,) distance of the tcp from the search space, m: the box over the zone plus 5 cm, from the table top up to
        `height` m; zero inside it."""
        env, tcp = self.env, self.env.sim.site_xpos[:, self.env.tcp_site]
        lo = torch.cat([self.lo, self.lo.new_tensor([env.table_z])])
        hi = torch.cat([self.lo + self.size, self.lo.new_tensor([env.table_z + height])])
        return ((lo - tcp).clamp(min=0) + (tcp - hi).clamp(min=0)).norm(dim=1)
