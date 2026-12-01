"""Touch memory in space (structured policy, `env.memory`): per world and episode, where the fingertips felt objects and
which table cells they swept, presented relative to the hand at every step.

Sits in `BinEnv`: `update` after each step's tactile reading (before the auto-reset, so an episode's last touches
still land in its own memory), `reset` with the episode, `view` in `BinEnv._obs`. All tensors on the env device; the
only loop is over the 5 pads.
    events  K contact events (pad-object contacts only: the table never counts): point and outward normal (base
            frame), force (N), finger id, insertion step. A new touch replaces the stored event nearest to it when
            that is within `merge_radius`, else the oldest (empty slots first): repeated touches of one spot refresh
            it instead of flooding the buffer, so the buffer keeps spatial coverage.
    grid    the novelty table-cell grid (`cell_size` over the object zone + 5 cm): channel 0 "swept" = a pad centre
            passed below `cell_height` above the table without touching an object; channel 1 "contact" = a pad
            touched an object whose contact point lies in the cell.
View (network input): per event [point (/0.1 m), normal, force / 5 N, finger one-hot (5), age / timeout] = 13
values, in the tcp frame with `hand_frame` (else base frame, point relative to the zone centre); grid channel 2 marks
the cell under the tcp (`hand_frame`; else zero).
"""

import math

import torch

MEM_DIM = 13


class TouchMemory:
    """Per-world touch events and swept / contact cells.

    Args:
        env: the `BinEnv` (config `memory`, `zone`, `collect.cell_size` / `cell_height`, sim, tactile pads).
    """

    def __init__(self, env):
        c, n, dev = env.cfg.memory, env.n, env.device
        self.env, self.k, self.merge, self.hand_frame = env, c.k, c.merge_radius, c.hand_frame
        self.cell, self.cell_h = env.cfg.collect.cell_size, env.cfg.collect.cell_height
        size = torch.tensor(env.cfg.zone.size, device=dev) + 0.1
        self.centre = torch.tensor([*env.cfg.zone.center, env.cfg.table.top_z], device=dev)
        self.lo = self.centre[:2] - size / 2
        self.shape = (3, *(math.ceil(float(x) / self.cell - 1e-6) for x in size))  # 1e-6: 0.55 / 0.05 is 11
        z = lambda *s, dt=torch.float32: torch.zeros(n, *s, dtype=dt, device=dev)  # noqa: E731
        self.point, self.normal, self.force = z(self.k, 3), z(self.k, 3), z(self.k)
        self.finger, self.born = z(self.k, dt=torch.long), z(self.k, dt=torch.long)
        self.valid = z(self.k, dt=torch.bool)
        self.cells = z(2, self.shape[1] * self.shape[2], dt=torch.bool)  # swept, contact

    def reset(self, mask: torch.Tensor) -> None:
        """Clear the worlds in `mask` (N,)."""
        self.valid &= ~mask[:, None]
        self.cells &= ~mask[:, None, None]

    def _cell(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Flat cell index (clamped) and inside-the-grid flag of points (..., 2)."""
        ij = ((xy - self.lo) / self.cell).floor().long()
        ok = (ij >= 0).all(-1) & (ij[..., 0] < self.shape[1]) & (ij[..., 1] < self.shape[2])
        return torch.where(ok, ij[..., 0] * self.shape[2] + ij[..., 1], 0), ok

    def update(self, r: dict, t: torch.Tensor) -> None:
        """Insert this step's pad-object touches and mark the cells. r: `Tactile.read` output; t: (N,) step index."""
        env = self.env
        touch = r["valid"] & (r["slot_force"].sum(-1) > 0)  # (N, 5): an object (not the table) pushes on the pad
        for i in range(5):
            p = r["point_base"][:, i]
            d = torch.where(self.valid, (self.point - p[:, None]).norm(dim=-1), torch.inf)
            dmin, near = d.min(1)
            oldest = torch.where(self.valid, self.born, -1).argmin(1)  # empty slots first
            j = torch.where(dmin < self.merge, near, oldest)
            sel = torch.nn.functional.one_hot(j, self.k).bool() & touch[:, i, None]  # (N, K), no host sync
            put = lambda buf, v: torch.where(sel.view(*sel.shape, *[1] * (buf.dim() - 2)), v.view(  # noqa: E731
                v.shape[0], 1, *v.shape[1:]), buf)
            self.point, self.normal = put(self.point, p), put(self.normal, r["normal_base"][:, i])
            self.force, self.born = put(self.force, r["force"][:, i]), put(self.born, t)
            self.finger, self.valid = put(self.finger, torch.full_like(t, i)), self.valid | sel
        pads = env.sim.geom_xpos[:, env.tactile.pad_geom]  # (N, 5, 3)
        idx, ok = self._cell(pads[..., :2])
        low = ok & (pads[..., 2] < env.table_z + self.cell_h) & ~touch
        cidx, cok = self._cell(r["point_base"][..., :2])
        for ch, (ix, on) in enumerate(((idx, low), (cidx, cok & touch))):
            hit = torch.zeros_like(self.cells[:, ch], dtype=torch.long).scatter_add_(1, ix, on.long()) > 0
            self.cells[:, ch] |= hit

    def view(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Network input of the current state.

        Args:
            t: (N,) step index of the observation (0 right after a reset).
        Returns:
            events (N, K, 13), valid (N, K) bool, grid (N, 3, H, W); events zero where not valid.
        """
        env = self.env
        tcp, rot = env.sim.site_xpos[:, env.tcp_site], env.sim.site_xmat[:, env.tcp_site]
        if self.hand_frame:
            p = torch.einsum("nji,nkj->nki", rot, self.point - tcp[:, None])
            nrm = torch.einsum("nji,nkj->nki", rot, self.normal)
        else:
            p, nrm = self.point - self.centre, self.normal
        age = (t[:, None] - self.born).float() * env.cfg.timestep * env.cfg.substeps / env.cfg.timeout
        finger = torch.nn.functional.one_hot(self.finger, 5).float()
        events = torch.cat([p / 0.1, nrm, (self.force / 5.0)[..., None], finger, age[..., None]], -1)
        events = events * self.valid[..., None]
        here = torch.zeros(env.n, self.cells.shape[-1], device=env.device)
        if self.hand_frame:
            idx, ok = self._cell(tcp[:, :2])
            here.scatter_(1, idx[:, None], ok[:, None].float())
        grid = torch.cat([self.cells.float(), here[:, None]], 1).view(env.n, *self.shape)
        return events, self.valid.clone(), grid
