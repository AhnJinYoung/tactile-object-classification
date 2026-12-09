"""Mass, centre of mass and inertia of a GSO object from its parts (`tacfind.assets.build`). The scan is voxelised
(generalised winding number, robust to small holes), every inside voxel takes the part of its nearest labelled
surface point, and each part's mass sits uniformly in its voxels (solid part) or in its outer voxel layer (hollow /
thin-walled part). CoM and inertia are then exact sums over the voxels for this model. Units: kg, m, mesh frame.
"""

import numpy as np
import torch

from tacfind.assets.parts import nearest


def winding_number(points: np.ndarray, tri: np.ndarray, budget: int = 2 ** 22) -> np.ndarray:
    """Generalised winding number (n,) of `points` (n, 3) w.r.t. triangles (F, 3, 3) (Van Oosterom-Strackee solid
    angles; ~1 inside a closed surface, ~0 outside, in between near holes). `budget`: point-triangle pairs per chunk."""
    t = torch.as_tensor(tri, dtype=torch.float64)
    out = []
    for p in torch.as_tensor(points, dtype=torch.float64).split(max(1, budget // len(tri))):
        a, b, c = (t[None, :, k] - p[:, None] for k in range(3))           # (n, F, 3)
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        det = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (a * c).sum(-1) * lb + (b * c).sum(-1) * la
        out.append(torch.atan2(det, den).sum(1) / (2 * torch.pi))
    return torch.cat(out).numpy()


def voxelise(verts: np.ndarray, faces: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Inside voxels of a mesh on a grid of about `target` cells over its bounding box.

    Returns:
        centres (k, 3) m of the inside voxels, shell (k,) bool (an inside voxel with an outside face neighbour),
        voxel edge h (m).
    """
    lo, hi = verts.min(0), verts.max(0)
    h = max(float(np.prod(hi - lo) / target) ** (1 / 3), 5e-4)
    axes = [np.arange(l + h / 2, u, h) for l, u in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    inside = np.abs(winding_number(grid.reshape(-1, 3), verts[faces])).reshape(grid.shape[:3]) > 0.5
    pad = np.pad(inside, 1)
    full = np.ones_like(inside)
    for ax in range(3):
        for s in (-1, 1):
            full &= np.roll(pad, s, ax)[1:-1, 1:-1, 1:-1]
    return grid[inside], (inside & ~full)[inside], h


def part_masses(parts: list[dict], vol: np.ndarray, area: np.ndarray, total: float | None) -> np.ndarray:
    """Mass (P,) kg of each part: material density x (part volume, or for a hollow part its surface x wall, at most
    its volume), all scaled to `total` kg when the object's mass is known; a part with a `share` (fraction of the
    known total) takes exactly that, the others split the rest in proportion.

    Args:
        parts: [{density kg/m^3, wall m, hollow bool, share (optional) float}].
        vol: (P,) enclosed volume of each part, m^3.
        area: (P,) surface area of each part, m^2.
        total: estimated mass of the whole object, kg, or None (the material model is the estimate).
    """
    raw = np.array([p["density"] * (min(a * p["wall"], v) if p["hollow"] and v > 0 else (v if v > 0 else a * p["wall"]))
                    for p, v, a in zip(parts, vol, area)])
    if total is None:
        return raw
    share = np.array([p.get("share") or 0.0 for p in parts])
    free = share == 0
    return np.where(free, raw * (total * (1 - share.sum())) / max(raw[free].sum(), 1e-12), share * total)


def body_inertia(pos: np.ndarray, m: np.ndarray, h: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, centre of mass (3,) and inertia about it (3, 3) of point masses `m` (k,) at `pos` (k, 3), each spread
    over a cube of edge `h` (adds m h^2 / 6 on the diagonal)."""
    total = float(m.sum())
    com = (m[:, None] * pos).sum(0) / total
    r = pos - com
    inertia = np.eye(3) * (m * (r * r).sum(1)).sum() - np.einsum("k,ki,kj->ij", m, r, r)
    return total, com, inertia + np.eye(3) * total * h * h / 6


def mass_model(verts: np.ndarray, faces: np.ndarray, cloud: np.ndarray, label: np.ndarray, surface_area: float,
               parts: list[dict], total: float | None, target: int) -> dict:
    """The object's mass properties under the part model, and those of a uniform solid of the same mass.

    Args:
        verts, faces: the scan mesh (m).
        cloud: (n, 3) labelled surface points; label: (n,) their part indices.
        surface_area: of the whole scan, m^2 (split over parts by their share of the area-uniform points).
        parts: [{density, wall, hollow}] per part.
        total: the object's estimated mass, kg, or None.
        target: voxel count of the grid.

    Returns:
        {mass, com (3,), inertia (3, 3), part_mass (P,), part_volume (P,), part_area (P,), voxel, voxels,
        uniform: {com, inertia}} (kg, m, kg m^2).
    """
    centres, shell, h = voxelise(verts, faces, target)
    vlabel = label[nearest(centres, cloud)[0]] if len(centres) else np.zeros(0, int)
    n_parts = len(parts)
    vol = np.bincount(vlabel, minlength=n_parts) * h ** 3
    area = np.bincount(label, minlength=n_parts) / len(label) * surface_area
    pm = part_masses(parts, vol, area, total)
    pos, w = [], []
    for k, p in enumerate(parts):
        sel = (vlabel == k) & (shell if p["hollow"] else True)
        if not sel.any():                                  # thinner than a voxel: its mass sits on its surface points
            sel_pts = cloud[label == k]
            pos.append(sel_pts), w.append(np.full(len(sel_pts), pm[k] / max(len(sel_pts), 1)))
            continue
        pos.append(centres[sel]), w.append(np.full(sel.sum(), pm[k] / sel.sum()))
    mass, com, inertia = body_inertia(np.concatenate(pos), np.concatenate(w), h)
    uniform = cloud if not len(centres) else centres
    _, ucom, uinertia = body_inertia(uniform, np.full(len(uniform), mass / len(uniform)), h)
    return {"mass": mass, "com": com, "inertia": inertia, "part_mass": pm, "part_volume": vol, "part_area": area,
            "voxel": h, "voxels": len(centres), "uniform": {"com": ucom, "inertia": uinertia}}
