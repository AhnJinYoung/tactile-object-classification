"""Outlines seen from above, as a few points each: of the hand (collision geometry) and of objects (point clouds).

Used once at start-up by the starts beside an object (`beside.py`), which need the true horizontal distance between
them. No convex hull of the whole: the space between thumb and fingers, or beside the handle of a hammer, stays open.
"""

import mujoco
import numpy as np
import torch

STEP = 0.003  # m: spacing of the dense samples from which the outline points are taken
REACH, SECTORS = 0.02, 12  # a cloud point is on the outline if no other one within REACH m lies in 3 of 12 sectors


def spread(p: torch.Tensor, use: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """m well spread points (B, m, D) of the sets p (B, P, D), among those in `use` (B, P) bool: always the one farthest
    from all chosen so far. Also (B,) the largest distance of a point in `use` from the chosen ones, m."""
    rows, far = torch.arange(len(p), device=p.device), torch.full(p.shape[:2], torch.inf, device=p.device)
    out, i = [], p.norm(dim=-1).masked_fill(~use, -1).argmax(1)
    for _ in range(m):
        out.append(p[rows, i])
        far = torch.minimum(far, (p - out[-1][:, None]).norm(dim=-1)).masked_fill(~use, -1)
        i = far.argmax(1)
    return torch.stack(out, 1), far.amax(1)


def cloud_outline(p: torch.Tensor, m: int) -> torch.Tensor:
    """m outline points (B, m, 2) of the clouds p (B, P, 2) seen from above."""
    d = p[:, None] - p[:, :, None]  # (B, P, P, 2) from each point to the others
    dist = d.norm(dim=-1)
    near = (dist < REACH) & (dist > 1e-6)
    sector = ((torch.atan2(d[..., 1], d[..., 0]) / (2 * torch.pi) + 0.5) * SECTORS).long().clamp(max=SECTORS - 1)
    empty = torch.stack([~(near & (sector == k)).any(-1) for k in range(SECTORS)], -1)  # (B, P, SECTORS)
    edge = (empty & empty.roll(1, -1) & empty.roll(2, -1)).any(-1)
    return spread(p, edge | ~edge.any(1, keepdim=True), m)[0]


def convex_ring(p: np.ndarray) -> np.ndarray:
    """Corners (C, 2) of the convex hull of p (P, 2), counter-clockwise (monotone chain)."""
    p, chains = np.unique(p, axis=0), []
    for q in (p, p[::-1]):
        chain = []
        for c in q:
            while len(chain) > 1:
                a, b = chain[-1] - chain[-2], c - chain[-1]
                if a[0] * b[1] - a[1] * b[0] > 0:
                    break
                chain.pop()
            chain.append(c)
        chains += chain[:-1]
    return np.array(chains)


def _inside(p: np.ndarray, ring: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """(P,) bool: p (P, 2) lies more than `margin` m inside the convex ring (C, 2)."""
    edge = np.roll(ring, -1, 0) - ring
    normal = np.stack([-edge[:, 1], edge[:, 0]], 1) / np.linalg.norm(edge, axis=1, keepdims=True)
    return (((p[:, None] - ring) * normal).sum(-1) > margin).all(1)


def geom_outline(m: mujoco.MjModel, d: mujoco.MjData, geoms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outline points (E, 2) and points filling the area (A, 2) of the union of collision geoms seen from above, world
    frame, every STEP m. A mesh collides as its convex hull; any other shape counts as its bounding sphere."""
    rings = []
    for g in geoms:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T
        else:
            a = np.linspace(0, 2 * np.pi, 33)[:-1]
            v = m.geom_rbound[g] * np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        rings.append(convex_ring((v + d.geom_xpos[g])[:, :2]))
    walk = [a + (b - a) * s for ring in rings for a, b in zip(ring, np.roll(ring, -1, 0))
            for s in np.linspace(0, 1, int(np.linalg.norm(b - a) / STEP) + 1, endpoint=False)]
    edge, corners = np.array(walk), np.concatenate(rings)
    lo, hi = corners.min(0), corners.max(0)
    grid = np.stack(np.meshgrid(*(np.arange(a, b, STEP) for a, b in zip(lo, hi))), -1).reshape(-1, 2)
    hidden = np.any([_inside(edge, r, 1e-5) for r in rings], 0)
    return edge[~hidden], np.concatenate([edge[~hidden], grid[np.any([_inside(grid, r) for r in rings], 0)]])
