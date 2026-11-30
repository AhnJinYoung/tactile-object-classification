"""Privileged object geometry: the teacher actor's object input (`policy=privileged`) and the reach reward.

Sits next to `BinEnv`: `actor_obs` is called from `BinEnv._obs` (state after any reset, so the first step of an
episode is seen too) when `env.actor_priv` is on, and `grasp_distance` from `CollectTask` for the reach term.
Every object is approximated by its oriented bounding box: the box of its surface cloud in the object frame (the
cloud frame is the body frame), posed by the body each step. Frames: "base" = world; "tcp" = the tcp site frame.
Positions given to the actor are in the tcp frame: the grasp geometry (thumb, fingers, palm) is fixed in that frame,
so "where is the object relative to my fingers" reads the same wherever the hand is and however it is turned; the
tcp pose itself is already in o_t.

Actor input per world (`ACTOR_PER_SLOT` x n_slots + 18 values), slots sorted by grasp distance (nearest first;
empty, fallen-off slots last and all zero):
    per slot (15)  available flag (1); box centre relative to the tcp, tcp frame, / 0.25 m (3); 6-D rotation of the
                   object in the tcp frame (6); box half-extents in the object frame / 0.1 m (3); thumb pad on it
                   (1); number of other pads on it / 4 (1)
    nearest (18)   vector from the palm and from each of the 5 pad centres to the closest point of the nearest
                   object's box, tcp frame, / 0.1 m (6 x 3); zero when no object is available
Grasp distance of an object: the smallest distance from the midpoint of the thumb pad and another pad (the best of the
four) to its box, m; zero when that midpoint is inside the box, i.e. the object sits between thumb and a finger.
"""

import torch

ACTOR_PER_SLOT = 15
N_NEAREST = 6  # palm + 5 pads


def rot6d(mat: torch.Tensor) -> torch.Tensor:
    """First two columns of rotation matrices (..., 3, 3) -> (..., 6)."""
    return mat[..., :, :2].transpose(-1, -2).reshape(*mat.shape[:-2], 6)


def actor_priv_dim(n_slots: int) -> int:
    """Size of the teacher actor's privileged input for `n_slots` object slots."""
    return ACTOR_PER_SLOT * n_slots + 3 * N_NEAREST


def closest_on_box(p: torch.Tensor, centre: torch.Tensor, rot: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Closest points of oriented boxes to query points.

    Args:
        p: (N, M, 3) query points, base frame, m. centre: (N, K, 3) box centres, base frame, m. rot: (N, K, 3, 3) box
            axes (object -> base). half: (N, K, 3) half-extents, m.
    Returns:
        (N, M, K, 3) closest point of box k to point m, base frame, m (the point itself when inside).
    """
    local = torch.einsum("nkji,nmkj->nmki", rot, p[:, :, None] - centre[:, None])
    local = torch.maximum(torch.minimum(local, half[:, None]), -half[:, None])
    return centre[:, None] + torch.einsum("nkij,nmkj->nmki", rot, local)


class ObjectGeometry:
    """Box model of the slot objects and the hand points used by the teacher input and the reach reward.

    Args:
        env: the `BinEnv` (clouds, slot bodies, tactile pad geoms, tcp site, palm geom).
    """

    def __init__(self, env):
        self.env = env
        cloud = env.clouds[..., :3]  # (n_lib, P, 3), object frame
        lo, hi = cloud.amin(1), cloud.amax(1)
        self.box_c, self.box_h = (hi + lo) / 2, (hi - lo) / 2  # (n_lib, 3) box centre offset and half-extents, m
        self.palm_geom = env.mjm.geom("hand/right_hand_C_MC").id  # palm collision mesh of the hand root body

    def boxes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Current boxes of the slot objects: centre (N, K, 3) base m, axes (N, K, 3, 3), half-extents (N, K, 3) m."""
        env = self.env
        rows, body, lib = torch.arange(env.n, device=env.device)[:, None], env.obj_body[env.active], env.lib_of(
            env.active)
        pos, rot = env.sim.xpos[rows, body], env.sim.xmat[rows, body]
        return pos + torch.einsum("nkij,nkj->nki", rot, self.box_c[lib]), rot, self.box_h[lib]

    def available(self) -> torch.Tensor:
        """(N, K) bool: the slot holds an object that is still on the table (not fallen off)."""
        return self.env.slot_valid & ~self.env.off_table

    def pads(self) -> torch.Tensor:
        """(N, 5, 3) pad centres (thumb..pinky), base frame, m."""
        return self.env.sim.geom_xpos[:, self.env.tactile.pad_geom]

    def grasp_distance(self, boxes: tuple | None = None) -> torch.Tensor:
        """(N, K) grasp distance of every slot object (module docstring), m; inf where not available."""
        centre, rot, half = boxes or self.boxes()
        pads = self.pads()
        mid = (pads[:, :1] + pads[:, 1:]) / 2  # (N, 4, 3) thumb-finger midpoints
        d = (closest_on_box(mid, centre, rot, half) - mid[:, :, None]).norm(dim=-1).amin(1)  # (N, K)
        return torch.where(self.available(), d, torch.inf)

    def actor_obs(self, r: dict, n_slots: int) -> torch.Tensor:
        """Teacher actor's privileged input (module docstring).

        Args:
            r: tactile reading (`Tactile.read`; uses "slot_force" (N, 5, K)). n_slots: padded slot count.
        Returns:
            (N, actor_priv_dim(n_slots)) float32.
        """
        env = self.env
        centre, rot, half = boxes = self.boxes()
        avail = self.available()
        order = self.grasp_distance(boxes).argsort(1)  # (N, K): nearest first, unavailable last
        tcp, tcp_rot = env.sim.site_xpos[:, env.tcp_site], env.sim.site_xmat[:, env.tcp_site]  # (N, 3), (N, 3, 3)
        to_tcp = lambda v: torch.einsum("nji,n...j->n...i", tcp_rot, v)  # noqa: E731  R_tcp^T v
        touch = r["slot_force"] > 0  # (N, 5, K)
        slot = torch.cat([avail[..., None].float(), to_tcp(centre - tcp[:, None]) / 0.25,
                          rot6d(torch.einsum("nji,nkjl->nkil", tcp_rot, rot)), half / 0.1,
                          touch[:, 0, :, None].float(), touch[:, 1:].sum(1)[..., None].float() / 4], -1)
        slot = slot * avail[..., None]  # (N, K, 15)
        slot = slot.gather(1, order[..., None].expand_as(slot))
        slot = torch.nn.functional.pad(slot, (0, 0, 0, n_slots - env.k))
        first = order[:, :1]  # nearest object
        pick = lambda x: x.gather(1, first.view(-1, 1, *[1] * (x.dim() - 2)).expand(-1, 1, *x.shape[2:]))  # noqa
        points = torch.cat([env.sim.geom_xpos[:, self.palm_geom, None], self.pads()], 1)  # (N, 6, 3)
        near = closest_on_box(points, pick(centre), pick(rot), pick(half))[:, :, 0]  # (N, 6, 3)
        near = to_tcp(near - points) / 0.1 * avail.any(1)[:, None, None]
        return torch.cat([slot.flatten(1), near.flatten(1)], 1).float()
