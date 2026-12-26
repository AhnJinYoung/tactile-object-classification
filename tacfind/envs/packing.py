"""Organised object placement for the settled-state bank (`objects.packing: shelf`, the GSO set): each scene's objects
rest on a face of their principal box, turned by a random yaw, and their real footprints (the axis-aligned rectangle of
the turned surface cloud) are packed largest first on shelves across the zone with a finger clearance between them;
the leftover room is then spread at random between objects and shelves, and the layout is mirrored at random, so no
cell or corner belongs to an object. Used by `BinEnv._drop` while the bank is built; episodes copy bank states.
All worlds at once as tensor ops (a loop over the K slots only).
`objects.packing: darts` (`throw`): random spots without a grid, for a zone too small for one cell per object.
"""

import mujoco
import numpy as np
import torch

# The six resting faces of a principal box: box axis a (sign s) points down. Signed permutation matrices (det +1)
# mapping box axes to world axes.
_FACES = []
for a in range(3):
    for s in (1.0, -1.0):
        b, c = (a + 1) % 3, (a + 2) % 3
        m = np.zeros((3, 3))
        m[2, a], m[0, b], m[1, c] = -s, 1.0, -s  # world z = -s * box a; det +1 for both signs
        _FACES.append(m)


def rest_frames(clouds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resting rotations of each library object on the six faces of its principal box.

    Args:
        clouds: (L, P, 3) surface points in the body frame, m.
    Returns:
        rot (L, 6, 3, 3) body -> world rotations (face down, box axes along x / y); area (L, 6) face areas, m^2.
    """
    rots, areas = [], []
    for pts in clouds:
        p = pts - pts.mean(0)
        _, vec = np.linalg.eigh(p.T @ p)
        vec[:, 2] *= np.linalg.det(vec)  # right-handed principal axes (columns)
        ext = np.ptp(p @ vec, axis=0)
        rots.append([f @ vec.T for f in _FACES])
        areas.append([ext[(a + 1) % 3] * ext[(a + 2) % 3] for a in range(3) for _ in (0, 1)])
    return np.asarray(rots), np.asarray(areas)


def mat_to_quat(rot: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotation matrices -> (..., 4) quaternions (w, x, y, z)."""
    out = np.zeros((*rot.shape[:-2], 4))
    for idx in np.ndindex(*rot.shape[:-2]):
        mujoco.mju_mat2Quat(out[idx], rot[idx].ravel())
    return out


class ShelfPacker:
    """Places a scene's objects on shelves across the zone (see the module docstring).

    Args:
        env: the `BinEnv` (zone, table, library clouds, generator, `objects.packing_gap` / `yaw_jitter`).
    """

    def __init__(self, env):
        self.env, dev, o = env, env.device, env.cfg.objects
        pts = env.clouds[..., :3].cpu().numpy().astype(np.float64)
        rot, area = rest_frames(pts)
        self.rot = torch.as_tensor(rot, dtype=torch.float32, device=dev)  # (L, 6, 3, 3)
        self.quat = torch.as_tensor(mat_to_quat(rot), dtype=torch.float32, device=dev)  # (L, 6, 4)
        self.area = torch.as_tensor(area, dtype=torch.float32, device=dev)  # (L, 6)
        self.gap, self.jitter = o.packing_gap, np.radians(o.yaw_jitter)
        self.lo = torch.tensor(env.cfg.zone.center, device=dev) - torch.tensor(env.cfg.zone.size, device=dev) / 2
        self.size = torch.tensor(env.cfg.zone.size, device=dev)

    def _pose(self, lib: torch.Tensor) -> tuple:
        """Random resting face (by face area) and yaw per slot: rotations (N, K, 2, 3, 3) for the yaw and the yaw
        turned by 90 deg, their footprints (N, K, 2, 2) and footprint centres (N, K, 2, 2), m."""
        env, gen = self.env, self.env.gen
        n, k = lib.shape
        face = torch.multinomial(self.area[lib].flatten(0, 1), 1, generator=gen).view(n, k)
        rest = self.rot[lib, face]  # (N, K, 3, 3)
        u = torch.rand(n, k, 2, generator=gen, device=env.device)
        yaw = (u[..., 0] * 4).floor() * (np.pi / 2) + (2 * u[..., 1] - 1) * self.jitter
        yaw = torch.stack([yaw, yaw + np.pi / 2], -1)  # (N, K, 2)
        c, s, zero, one = yaw.cos(), yaw.sin(), torch.zeros_like(yaw), torch.ones_like(yaw)
        rz = torch.stack([c, -s, zero, s, c, zero, zero, zero, one], -1).view(n, k, 2, 3, 3)
        rot = rz @ rest[:, :, None]
        p = torch.einsum("nkvij,nkpj->nkvpi", rot, env.clouds[lib][..., :3])  # (N, K, 2, P, 3)
        lo, hi = p.amin(3), p.amax(3)
        return rot, face, yaw, (hi - lo)[..., :2], ((hi + lo) / 2)[..., :2], -lo[..., 2]

    def place(self, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack the valid slots of the masked worlds; slots that do not fit become invalid (`env.slot_valid`).

        Returns:
            xy (N, K, 2) body positions, base frame, m; z (N, K) spawn heights, m; quat (N, K, 4) (w, x, y, z).
        """
        env, gen, dev, gap = self.env, self.env.gen, self.env.device, self.gap
        lib, valid = env.lib_of(env.active), env.slot_valid.clone()
        n, k = lib.shape
        rot, face, yaw, foot, mid, below = self._pose(lib)
        # turn by 90 deg when the drawn yaw does not fit the zone's depth (x) but the turned one does
        turn = (foot[..., 0, 0] > self.size[0]) & (foot[..., 1, 0] <= self.size[0])
        pick = lambda t: torch.where(turn.view(n, k, *[1] * (t.dim() - 3)), t[:, :, 1], t[:, :, 0])  # noqa: E731
        rot, foot, mid, below, yaw = pick(rot), pick(foot), pick(mid), pick(below[..., None])[..., 0], pick(
            yaw[..., None])[..., 0]
        order = torch.where(valid, foot.prod(-1), -1.0).argsort(1, descending=True)  # largest footprint first
        rows = torch.arange(n, device=dev)
        shelf_x, shelf_d, cur_y = (torch.zeros(n, device=dev) for _ in range(3))
        n_shelf = torch.zeros(n, dtype=torch.long, device=dev)
        corner = torch.zeros(n, k, 2, device=dev)
        shelf = torch.full((n, k), -1, dtype=torch.long, device=dev)
        W, L = self.size.tolist()
        for i in range(k):
            j = order[:, i]
            dx, dy, ok = foot[rows, j, 0], foot[rows, j, 1], valid[rows, j]
            here = ok & (n_shelf > 0) & (cur_y + dy <= L) & (shelf_x + dx <= W)
            new_x = torch.where(n_shelf > 0, shelf_x + shelf_d + gap, 0.0)
            new = ok & ~here & (new_x + dx <= W) & (dy <= L)
            shelf_x = torch.where(new, new_x, shelf_x)
            shelf_d = torch.where(new, dx, torch.where(here, torch.maximum(shelf_d, dx), shelf_d))
            y0 = torch.where(new, 0.0, cur_y)
            n_shelf = n_shelf + new.long()
            placed = here | new
            cur_y = torch.where(placed, y0 + dy + gap, cur_y)
            corner[rows, j] = torch.where(placed[:, None], torch.stack([shelf_x, y0], 1), corner[rows, j])
            shelf[rows, j] = torch.where(placed, n_shelf - 1, -1)
            valid[rows, j] = placed
        corner = self._spread(corner, foot, shelf, valid)
        flip = torch.rand(n, 1, 2, generator=gen, device=dev) < 0.5  # mirror the layout in x and / or y
        corner = torch.where(flip, self.size - corner - foot, corner)
        xy = self.lo + corner + foot / 2 - mid
        env.slot_valid = torch.where(mask[:, None], valid, env.slot_valid)
        quat = self._quat(lib, face, yaw)
        return xy, env.table_z + below + 0.005, quat

    def _spread(self, corner, foot, shelf, valid) -> torch.Tensor:
        """Spread each shelf's leftover length at random between its objects, the shelves' leftover depth between the
        shelves, and place an object shallower than its shelf at a random depth inside it (N, K, 2)."""
        gen, dev, (n, k) = self.env.gen, self.env.device, shelf.shape
        W, L = self.size.tolist()
        u = torch.rand(n, k + 1, 3, generator=gen, device=dev)
        same = (shelf[:, :, None] == shelf[:, None, :]) & valid[:, :, None] & valid[:, None, :]  # (N, K, K)
        upto = same & (corner[:, None, :, 1] <= corner[:, :, None, 1])  # objects at or before me on my shelf
        end = torch.where(same, corner[:, None, :, 1] + foot[:, None, :, 1], 0.0).amax(2)  # (N, K) shelf length
        w = u[:, :k, 0] * valid
        frac = (upto * w[:, None]).sum(2) / ((same * w[:, None]).sum(2) + u[:, k:, 0])
        dy = (L - end).clamp(min=0) * frac
        s_onehot = torch.nn.functional.one_hot(shelf.clamp(min=0), k).float() * valid[..., None]  # (N, K, S)
        depth = torch.where(same, foot[:, None, :, 0], 0.0).amax(2)  # (N, K) my shelf's depth
        last = torch.where(valid, corner[..., 0] + depth, 0.0).amax(1)  # (N,) end of the last shelf
        v = u[:, :k, 1] * (s_onehot.sum(1) > 0)  # (N, S) weights of used shelves
        shelf_frac = v.cumsum(1) / (v.sum(1, keepdim=True) + u[:, k, 1:2])
        dx_shelf = (W - last).clamp(min=0)[:, None] * (s_onehot * shelf_frac[:, None]).sum(2)
        dx_in = (depth - foot[..., 0]).clamp(min=0) * u[:, :k, 2]
        return corner + torch.stack([dx_shelf + dx_in, dy], -1)

    def _quat(self, lib, face, yaw) -> torch.Tensor:
        """(N, K, 4) yaw (about world z) after the resting rotation, (w, x, y, z)."""
        q, h = self.quat[lib, face], yaw / 2
        w, x, y, z = q.unbind(-1)
        c, s = h.cos(), h.sin()
        return torch.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], -1)


def throw(env, tries: int = 48) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`packing: darts`: every object in a random 3-D orientation at the first of `tries` uniform spots in the zone where
    the circle around its footprint keeps `objects.packing_gap` from the objects before it. The wanted objects
    (`env.slot_valid`) come first; one without such a spot is replaced by a spare object of the set while there are any.

    Returns:
        xy (N, K, 2), z (N, K), m, just above the table; quat (N, K, 4); valid (N, K) bool: the slots that hold an object.
    """
    n, k, dev, gen = env.n, env.k, env.device, env.gen
    size, centre = (torch.tensor(v, device=dev) for v in (env.cfg.zone.size, env.cfg.zone.center))
    quat = torch.nn.functional.normalize(torch.randn(n, k, 4, generator=gen, device=dev), dim=-1)
    cloud = env.clouds[env.lib_of(env.active), :, :3]  # (N, K, P, 3) object frame
    turn = 2 * torch.cross(quat[..., None, 1:].expand_as(cloud), cloud, dim=-1)
    cloud = cloud + quat[..., None, :1] * turn + torch.cross(quat[..., None, 1:].expand_as(cloud), turn, dim=-1)
    radius, z = cloud[..., :2].norm(dim=-1).amax(-1), env.table_z + 0.005 - cloud[..., 2].amin(-1)  # (N, K) m
    spots = centre + (torch.rand(n, k, tries, 2, generator=gen, device=dev) - 0.5) * size
    wanted, rows = env.slot_valid.sum(1), torch.arange(n, device=dev)
    xy, valid = spots[:, :, 0].clone(), torch.zeros_like(env.slot_valid)
    for j in range(k):  # filled slots come first: the wanted objects, then the spares
        room = torch.cdist(spots[:, j], xy) - radius[:, None] - radius[:, j, None, None] - env.cfg.objects.packing_gap
        free = (room.masked_fill(~valid[:, None], 1.0) >= 0).all(2)  # (N, T) clear of the objects placed so far
        xy[rows, j] = spots[rows, j, free.float().argmax(1)]
        valid[:, j] = free.any(1) & (valid.sum(1) < wanted)
    return xy, z, quat, valid
