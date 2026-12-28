"""Rigid fits of check 4 (`prior_grasps.py`): weighted point fit (palm placement) and mesh registration (our YCB meshes
are re-aligned and re-centred copies of the scans DexYCB used, so each object needs one fixed transform)."""

from itertools import permutations, product
from pathlib import Path

import numpy as np
import torch

from tacfind.envs.ycb import sample_mesh


def kabsch(p: np.ndarray, q: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rotation r (3, 3) and translation t (3,) that minimise sum w |r p + t - q|^2 over points p, q (N, 3), m."""
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    w = w[:, None] / w.sum()
    cp, cq = (w * p).sum(0), (w * q).sum(0)
    u, _, vt = np.linalg.svd((w * (p - cp)).T @ (q - cq))
    r = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return r, cq - r @ cp


def nearest(p: np.ndarray, q: np.ndarray, chunk: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Distance (N,), m, and index (N,) of the nearest of the points q (M, 3) for every point p (N, 3)."""
    p, q = (torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in (p, q))
    d, i = zip(*(torch.cdist(x, q).min(1) for x in p.split(chunk)))
    return torch.cat(d).numpy().astype(float), torch.cat(i).numpy()


def rms(x: np.ndarray) -> float:
    """Root mean square."""
    return float(np.sqrt(np.square(x).mean()))


def register(src: np.ndarray, dst: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Rigid transform (r, t), dst ~ r src + t, of two samplings (N, 3), (M, 3), m, of the same surface.

    Nearest-point iterations from all 24 ways to match the two sets' principal axes; the best few are refined on n
    points. An object that looks the same after a turn (cans, boxes) may come out turned: the surfaces still coincide.
    """
    rng = np.random.default_rng(seed)
    few = lambda x, n: x[rng.permutation(len(x))[:n]]  # noqa: E731

    def icp(r: np.ndarray, t: np.ndarray, n: int, iters: int) -> tuple[float, np.ndarray, np.ndarray]:
        a, b = few(src, n), few(dst, 2 * n)
        for _ in range(iters):
            x = a @ r.T + t
            (_, i), (_, j) = nearest(x, b), nearest(b, x)  # both ways: a part must not match the whole
            r, t = kabsch(np.vstack([a, a[j]]), np.vstack([b[i], b]))
        x = a @ r.T + t
        return rms(np.concatenate([nearest(x, b)[0], nearest(b, x)[0]])), r, t

    axes_s, axes_d = (np.linalg.svd(x - x.mean(0), full_matrices=False)[2].T for x in (src, dst))
    starts = []
    for perm, sign in product(permutations(range(3)), product((1, -1), repeat=3)):
        r = axes_d @ (np.eye(3)[list(perm)] * np.array(sign)[:, None]) @ axes_s.T
        if np.linalg.det(r) > 0:
            starts.append(icp(r, dst.mean(0) - r @ src.mean(0), 500, 10))
    best = sorted(starts, key=lambda s: s[0])[:4]
    return min((icp(r, t, n, 60) for _, r, t in best), key=lambda s: s[0])[1:]


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (V, 3), m, and triangles (F, 3) of a Wavefront file (text only, nothing else is read)."""
    v, f = [], []
    for line in path.read_text().splitlines():
        x = line.split()
        if x[:1] == ["v"]:
            v.append([float(k) for k in x[1:4]])
        elif x[:1] == ["f"]:
            f.append([int(k.split("/")[0]) - 1 for k in x[1:4]])
    return np.array(v), np.array(f)


def register_object(verts: np.ndarray, faces: np.ndarray, model: Path) -> dict:
    """Our mesh (V, 3), (F, 3) against DexYCB's model directory (`points.xyz`, `textured_simple.obj`).

    Returns r, t (dex = r ours + t), `surface` (200000, 3) samples of our mesh in our frame, and the rms surface
    distances, m: `rms_points` (DexYCB's points.xyz to our surface), `rms_mesh` (their mesh to ours),
    `rms_back` (ours to theirs).
    """
    rng = np.random.default_rng(0)
    ours = sample_mesh(verts, faces, 200_000, rng)[:, :3].astype(float)
    theirs = sample_mesh(*read_obj(model / "textured_simple.obj"), 200_000, rng)[:, :3].astype(float)
    r, t = register(ours[:20_000], theirs[:20_000])
    back = lambda x: (x - t) @ r  # noqa: E731
    return {"r": r, "t": t, "surface": ours,
            "rms_points": rms(nearest(back(np.loadtxt(model / "points.xyz")), ours)[0]),
            "rms_mesh": rms(nearest(back(theirs[:20_000]), ours)[0]),
            "rms_back": rms(nearest(ours[:20_000] @ r.T + t, theirs)[0])}
