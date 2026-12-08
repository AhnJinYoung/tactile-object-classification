"""Geometry of the object library for the confusability analysis (`confusability.py`; no network involved).

How different two objects are as shapes: sizes (principal extents, volume, largest radius) and pairwise Chamfer
distances of their surface clouds, as given, after the best rigid alignment (a coarse rotation search over
`rotations()` on a subsample, then ICP on the full clouds) and after scaling both to unit RMS radius (shape only).
Two clouds per object: the target encoder's 512-point cloud of the visual scan, and the "felt" cloud sampled from the
CoACD collision hulls the fingertips actually touch in the simulation (the union's surface: hull points inside another
hull are dropped), denser than the scan cloud so that the Chamfer sampling floor (`felt_floor`: two independent
samples of the same surface) stays well below the distances that matter. Pure torch on the CPU; library-sized
(56 objects, 1540 pairs). Recompute the geometry of an existing library.npz:
    python -m tacfind.diagnostics.confuse_shapes <confusability dir>
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import Tensor

from tacfind.envs import ycb


def felt_cloud(root: Path, name: str, n: int, rng: np.random.Generator, inside_tol: float = 5e-4) -> np.ndarray:
    """(n, 3) points (m, object = file frame) on the surface of the union of the object's collision hulls."""
    spec = mujoco.MjSpec()
    hulls = sorted((root / ycb.MESH_DIR / name).glob("textured_coacd_*.stl"))
    for k, f in enumerate(hulls):
        spec.add_mesh(name=f"h{k}", file=str(f))
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"h{k}")
    m = spec.compile()
    tris, planes = [], []
    for g in range(m.ngeom):
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[g])  # MuJoCo centres each mesh; its geom pose puts it back
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]] @ rot.reshape(3, 3).T + m.geom_pos[g]
        t = v[m.mesh_face[m.mesh_faceadr[k]:][:m.mesh_facenum[k]]]  # (F, 3, 3)
        nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-12)
        nrm *= np.sign(((t[:, 0] - v.mean(0)) * nrm).sum(1, keepdims=True))  # outward (the hull is convex)
        tris.append(t)
        planes.append((nrm, (nrm * t[:, 0]).sum(1)))
    pts, owner = [], []
    for g, t in enumerate(tris):  # 4x oversampling, then the points inside another hull go
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        f = rng.choice(len(t), 4 * n, p=area / area.sum())
        a, b = rng.uniform(size=(2, 4 * n))
        a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
        pts.append(t[f, 0] + a[:, None] * (t[f, 1] - t[f, 0]) + b[:, None] * (t[f, 2] - t[f, 0]))
        owner.append(np.full(4 * n, g))
    weight = np.concatenate([np.full(4 * n, np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]),
                                                           axis=1).sum()) for t in tris])
    pts, owner = np.concatenate(pts), np.concatenate(owner)
    keep = np.ones(len(pts), bool)
    for g, (nrm, off) in enumerate(planes):
        inside = (pts @ nrm.T - off < -inside_tol).all(1) & (owner != g)
        keep &= ~inside
    p = weight[keep] / weight[keep].sum()  # every hull's points carry its total area: area-uniform over the union
    return pts[keep][rng.choice(int(keep.sum()), n, replace=False, p=p)].astype(np.float32)


def sizes(cloud: Tensor) -> dict[str, Tensor]:
    """Principal extents (L, 3) sorted descending (m) and largest radius from the centroid (L,) of clouds (L, P, 3)."""
    c = cloud - cloud.mean(1, keepdim=True)
    _, _, vt = torch.linalg.svd(c, full_matrices=False)  # (L, 3, 3) principal axes
    proj = c @ vt.transpose(1, 2)
    ext = (proj.amax(1) - proj.amin(1)).sort(1, descending=True).values
    return {"extents": ext, "radius": c.norm(dim=-1).amax(1)}


def chamfer(a: Tensor, b: Tensor) -> Tensor:
    """Symmetric Chamfer distance: the mean of the two directions' mean nearest-neighbour distance (units of the
    input). a: (..., P, 3), b: (..., Q, 3); returns (...)."""
    d = torch.cdist(a, b)
    return 0.5 * (d.amin(-1).mean(-1) + d.amin(-2).mean(-1))


def rotations(n_random: int = 96, seed: int = 0) -> Tensor:
    """(24 + n_random, 3, 3): the 24 rotations of the cube and seeded uniformly random ones."""
    perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0)]
    mats = []
    for p in perms:
        for s in np.array(np.meshgrid([1, -1], [1, -1], [1, -1])).T.reshape(-1, 3):
            m = np.eye(3)[list(p)] * s[:, None]
            if np.linalg.det(m) > 0:
                mats.append(m)
    q = torch.randn(n_random, 4, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    w, x, y, z = (q / q.norm(dim=1, keepdim=True)).T
    rnd = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                       2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                       2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
    return torch.cat([torch.tensor(np.array(mats)), rnd]).float()


def icp(src: Tensor, dst: Tensor, rot: Tensor, iters: int = 20) -> tuple[Tensor, Tensor]:
    """Rigid ICP from initial rotations; symmetric correspondences (both directions' nearest neighbours). Runs on
    the clouds' device.

    Args:
        src, dst: (B, P, 3) centred clouds. rot: (B, 3, 3) initial rotation of src.
    Returns:
        rotation (B, 3, 3) and translation (B, 1, 3) moving src onto dst: `src @ r.transpose(1, 2) + t`.
    """
    r, t = rot.to(src), torch.zeros(len(src), 1, 3, device=src.device)
    b = torch.arange(len(src), device=src.device)[:, None]
    for _ in range(iters):
        d = torch.cdist(src @ r.transpose(1, 2) + t, dst)
        a_src = torch.cat([src, src[b, d.argmin(1)]], 1)  # src points matched to dst, and dst's nearest src points
        a_dst = torch.cat([dst[b, d.argmin(2)], dst], 1)
        ca, cb = a_src.mean(1, keepdim=True), a_dst.mean(1, keepdim=True)
        u, _, vt = torch.linalg.svd((a_src - ca).transpose(1, 2) @ (a_dst - cb))
        fix = torch.ones(len(src), 3, device=src.device)
        fix[:, 2] = torch.sign(torch.linalg.det(vt.transpose(1, 2) @ u.transpose(1, 2)))
        r = vt.transpose(1, 2) @ torch.diag_embed(fix) @ u.transpose(1, 2)
        t = cb - ca @ r.transpose(1, 2)
    return r, t


def aligned_chamfer(clouds: Tensor, sub: int = 128, top: int = 3, chunk: int = 16) -> Tensor:
    """(L, L) Chamfer distance after the best rigid alignment of every pair (symmetric; diagonal 0).

    Args:
        clouds: (L, P, 3) centred clouds. sub: points of the coarse rotation search. top: best coarse rotations
            refined by ICP. chunk: pairs per batch.
    """
    rots, n = rotations(), len(clouds)
    i, j = torch.triu_indices(n, n, 1)
    out = torch.zeros(n, n)
    for s in range(0, len(i), chunk):
        a, b = clouds[i[s:s + chunk]], clouds[j[s:s + chunk]]  # (B, P, 3)
        rotated = torch.einsum("rkl,bpl->brpk", rots, a[:, :sub])  # (B, R, sub, 3)
        coarse = chamfer(rotated, b[:, None, :sub].expand_as(rotated))  # (B, R)
        best = coarse.topk(top, 1, largest=False).indices  # (B, top)
        src, dst = a.repeat_interleave(top, 0), b.repeat_interleave(top, 0)
        r, t = icp(src, dst, rots[best.flatten()])
        fine = chamfer(src @ r.transpose(1, 2) + t, dst)
        out[i[s:s + chunk], j[s:s + chunk]] = fine.view(-1, top).amin(1)
    return out + out.T


def pair_geometry(cloud: Tensor) -> dict[str, Tensor]:
    """Size and pairwise shape distances of clouds (L, P, 3) in m: chamfer_raw (as given, object frames),
    chamfer_aligned (best rigid alignment, m) and chamfer_shape (both at unit RMS radius, then aligned;
    dimensionless), each (L, L); extents (L, 3), radius (L,), rms (L,) m."""
    c = cloud - cloud.mean(1, keepdim=True)
    rms = c.square().sum(-1).mean(1).sqrt()
    raw = torch.stack([chamfer(cloud[k][None], cloud) for k in range(len(cloud))])
    return sizes(cloud) | {"rms": rms, "chamfer_raw": raw, "chamfer_aligned": aligned_chamfer(c),
                           "chamfer_shape": aligned_chamfer(c / rms[:, None, None])}


def library_geometry(root: Path, visual: np.ndarray, n: int = 2048, seed: int = 0) -> dict[str, np.ndarray]:
    """Geometry of the whole YCB library (order of `ycb.OBJECTS`).

    Args:
        root: fetched assets (third_party). visual: (L, P, >=3) the target encoder's clouds (m).
    Returns:
        numpy arrays: mesh volume (L,) m^3, the first 512 felt points (L, 512, 3), `pair_geometry` of the visual
        clouds ("vis_*") and of the n-point felt clouds ("felt_*"), felt_vs_visual (L,) Chamfer between an object's
        felt and visual cloud (m), felt_floor (L,) Chamfer between two independent felt samples of one object (m).
    """
    rng = np.random.default_rng(seed)
    names = list(ycb.OBJECTS)
    felt = torch.tensor(np.stack([felt_cloud(root, k, n, rng) for k in names]))
    vis = torch.as_tensor(visual[..., :3]).float()
    out = {f"vis_{k}": v for k, v in pair_geometry(vis).items()}
    out |= {f"felt_{k}": v for k, v in pair_geometry(felt).items()}
    again = torch.tensor(np.stack([felt_cloud(root, k, n, rng) for k in names]))
    out |= {"felt_vs_visual": chamfer(felt, vis), "felt_floor": chamfer(felt, again), "felt_cloud": felt[:, :512],
            "volume": torch.tensor([ycb.load_mesh(root, k)[2] for k in names])}
    return {k: v.numpy() for k, v in out.items()}


if __name__ == "__main__":
    path = Path(sys.argv[1]) / "library.npz"
    lib = dict(np.load(path))
    lib |= library_geometry(Path(__file__).resolve().parents[2] / "third_party", lib["cloud"])
    np.savez_compressed(path, **lib)
