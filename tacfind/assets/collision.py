"""Collision pieces of a GSO object (`tacfind.assets.build`): a CoACD convex decomposition that keeps cavities (cups
stay open), the "felt" surface of the pieces (their union's outer surface, the only surface a finger can touch), its
Chamfer distance to the scan, and each piece's part. Units: m, mesh frame.
"""

import numpy as np

from tacfind.assets.parts import nearest
from tacfind.assets.surface import sample_surface

CLEAR = 5e-4  # m: a felt-surface sample must lie this far outside every other piece (faces two pieces share
              # lie inside the object and cannot be touched)


def decompose(verts: np.ndarray, faces: np.ndarray, threshold: float, max_hulls: int, seed: int = 0) -> list[tuple]:
    """CoACD pieces [(vertices (k, 3), triangles (t, 3))] of a mesh (`threshold`: concavity bound; `max_hulls`: cap,
    -1 for none). CoACD is imported here: only the asset build needs it (`pip install coacd`)."""
    import coacd

    coacd.set_log_level("error")
    pieces = coacd.run_coacd(coacd.Mesh(verts, faces), threshold=threshold, max_convex_hull=max_hulls, seed=seed)
    return [(np.asarray(v, float), np.asarray(f, int)) for v, f in pieces]


def planes(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normals (t, 3) and offsets (t,) of a convex piece's faces: inside means n . x - d < 0."""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    keep = np.linalg.norm(n, axis=1) > 1e-14
    n = n[keep] / np.linalg.norm(n[keep], axis=1, keepdims=True)
    d = (n * v[f[keep, 0]]).sum(1)
    flip = (n @ v.mean(0) - d) > 0                        # orient by the centroid, whatever the winding
    return np.where(flip[:, None], -n, n), np.where(flip, -d, d)


def depth(points: np.ndarray, pieces: list[tuple]) -> np.ndarray:
    """(n, P) max_j(n_j . x - d_j) per piece: negative inside it (a lower bound of the depth), positive outside."""
    out = []
    for v, f in pieces:
        n, d = planes(v, f)
        out.append((points @ n.T - d).max(1))
    return np.stack(out, 1)


def felt_surface(pieces: list[tuple], n: int, rng: np.random.Generator) -> np.ndarray:
    """Up to `n` points (k, 3) on the pieces' union surface: area-uniform samples of every piece, minus those inside
    or on another piece (within `CLEAR`)."""
    areas = np.array([np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
                      for v, f in pieces])
    counts = np.maximum(1, np.round(n * areas / areas.sum()).astype(int))
    pts, owner = [], []
    for k, ((v, f), c) in enumerate(zip(pieces, counts)):
        pts.append(sample_surface(v, f, np.zeros((0, 2)), np.zeros((len(f), 3), int), None, c, rng)["xyz"])
        owner.append(np.full(c, k))
    pts, owner = np.concatenate(pts), np.concatenate(owner)
    dep = depth(pts, pieces)
    dep[np.arange(len(pts)), owner] = np.inf
    return pts[dep.min(1) > CLEAR]


def chamfer(scan: np.ndarray, felt: np.ndarray) -> dict[str, float]:
    """Felt-vs-scan distances in mm: mean scan -> felt, mean felt -> scan, their mean, and the 95th percentile of
    scan -> felt (filled cavities show there)."""
    a, b = nearest(scan, felt)[1] * 1e3, nearest(felt, scan)[1] * 1e3
    return {"scan_to_felt": float(a.mean()), "felt_to_scan": float(b.mean()), "mean": float((a.mean() + b.mean()) / 2),
            "p95": float(np.percentile(a, 95))}


def piece_parts(pieces: list[tuple], cloud: np.ndarray, label: np.ndarray, n_parts: int) -> np.ndarray:
    """Part (P,) of each piece: the majority part of the cloud points whose closest piece it is (a piece no point
    chose takes the part of the point nearest its centroid)."""
    closest = depth(cloud, pieces).argmin(1)
    out = np.empty(len(pieces), int)
    for k, (v, _) in enumerate(pieces):
        mine = label[closest == k]
        if len(mine):
            out[k] = np.bincount(mine, minlength=n_parts).argmax()
        else:
            out[k] = label[nearest(v.mean(0)[None], cloud)[0][0]]
    return out
