"""Shape distances between the Google Scanned Objects, for the GSO shape groups of the report's Objects tab
(`gso_groups.py` groups the objects with them). Runs where the dataset lives (the shared server), on one GPU:

    python -m tacfind.report.gso_shapes <data dir> <out.npz> [--device cuda:0]

Distance of two objects: the symmetric Chamfer distance (mm) between surface clouds of their visual meshes
(`<data dir>/msj/models/<name>/model.obj`) at true scale, after the best rigid alignment. Same definition and search
as `felt_aligned` of the YCB confusability study (`tacfind.diagnostics.confuse_shapes`: coarse search over the 24
cube rotations and 96 random ones on a subsample, ICP from the best three), with two changes for objects up to
0.5 m: both clouds start in their principal frame (centred, PCA axes, right-handed), so the cube rotations cover
every sign flip and axis swap PCA leaves open; and the final distance takes each object's `QUERY` points against the
other's dense `DENSE`-point cloud, which keeps the sampling floor (`floor_mm`: an object against itself) near 1 mm.
Pairs whose principal extents differ by more than `MAX_GAP` mm on some axis are not compared (never the same shape).
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from tacfind.diagnostics.confuse_shapes import chamfer, icp, rotations
from tacfind.proc import set_title
from tacfind.report.gso_catalogue import read_obj

QUERY, DENSE, SUB, ICP_PTS, TOP = 2048, 65536, 256, 1024, 3
MAX_GAP = 50.0  # mm


def surface_points(verts: np.ndarray, faces: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, 3) points uniform by area on a triangle mesh (units of `verts`)."""
    t = verts[faces]  # (F, 3, 3)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    f = rng.choice(len(t), n, p=area / area.sum())
    a, b = rng.uniform(size=(2, n))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    return t[f, 0] + a[:, None] * (t[f, 1] - t[f, 0]) + b[:, None] * (t[f, 2] - t[f, 0])


def principal_frame(dense: np.ndarray, *clouds: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Clouds moved into the principal frame of `dense` (centroid at 0, axes by decreasing spread, right-handed).

    Returns:
        [dense, *clouds] in that frame, and the extents along the three axes (3,), sorted descending.
    """
    c = dense.mean(0)
    _, _, vt = np.linalg.svd(dense - c, full_matrices=False)
    vt[2] *= np.sign(np.linalg.det(vt))
    moved = [(x - c) @ vt.T for x in (dense, *clouds)]
    return moved, np.sort(np.ptp(moved[0], 0))[::-1].copy()


def object_clouds(model: Path, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Query (QUERY, 3) and dense (DENSE, 3) surface clouds (mm, principal frame) and extents (3,) mm of one mesh."""
    verts, faces = read_obj(model / "model.obj")
    rng = np.random.default_rng(seed)
    (dense, query), ext = principal_frame(1000 * surface_points(verts, faces, DENSE, rng),
                                          1000 * surface_points(verts, faces, QUERY, rng))
    return query.astype(np.float32), dense.astype(np.float32), ext.astype(np.float32)


def nearest_mean(a: Tensor, b: Tensor) -> Tensor:
    """(B,) mean distance from each point of a (B, P, 3) to its nearest point of b (B, Q, 3)."""
    return torch.cdist(a, b).amin(-1).mean(-1)


def pair_distances(query: Tensor, dense: Tensor, i: Tensor, j: Tensor, chunk: int = 16) -> Tensor:
    """Aligned symmetric Chamfer distance (mm) of the pairs (i, j).

    Args:
        query: (L, QUERY, 3), dense: (L, DENSE, 3) clouds (mm, principal frames) on one device. i, j: (P,) indices.
        chunk: pairs per batch (the final step holds chunk x QUERY x DENSE distances).
    Returns:
        (P,) distances on the clouds' device.
    """
    rots, out = rotations().to(query), torch.empty(len(i), device=query.device)
    for s in range(0, len(i), chunk):
        a, b = query[i[s:s + chunk]], query[j[s:s + chunk]]  # (B, QUERY, 3)
        rotated = torch.einsum("rkl,bpl->brpk", rots, a[:, :SUB])  # (B, R, SUB, 3)
        coarse = chamfer(rotated, b[:, None, :SUB].expand_as(rotated))  # (B, R)
        best = coarse.topk(TOP, 1, largest=False).indices.flatten()
        src, dst = a[:, :ICP_PTS].repeat_interleave(TOP, 0), b[:, :ICP_PTS].repeat_interleave(TOP, 0)
        r, t = icp(src, dst, rots[best])
        k = chamfer(src @ r.transpose(1, 2) + t, dst).view(-1, TOP).argmin(1)
        k = k + TOP * torch.arange(len(a), device=a.device)
        r, t = r[k], t[k]  # best pose per pair: A's points into B's frame
        a_in_b = a @ r.transpose(1, 2) + t
        b_in_a = (b - t) @ r  # inverse pose, so that only query clouds are moved
        out[s:s + chunk] = 0.5 * (nearest_mean(a_in_b, dense[j[s:s + chunk]])
                                  + nearest_mean(b_in_a, dense[i[s:s + chunk]]))
    return out


def shape_distances(data: Path, device: str, workers: int = 12, chunk: int = 16) -> dict[str, np.ndarray]:
    """Clouds of every meshed object of the MuJoCo port, then the distances of every pair within `MAX_GAP`.

    Returns:
        {names (L,), extents_mm (L, 3) principal extents, floor_mm (L,) an object against itself, i, j (P,) pair
        indices (i < j), chamfer_mm (P,), gap_mm (P,) largest difference of the sorted extents, max_gap_mm}.
    """
    models = sorted(p for p in (data / "msj" / "models").iterdir() if (p / "model.obj").is_file())
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        clouds = list(pool.map(object_clouds, models, range(len(models))))
    print(f"{len(models)} clouds in {time.time() - t0:.0f} s", flush=True)
    query, dense, ext = (torch.tensor(np.stack(x), device=device) for x in zip(*clouds))
    gap = (ext[:, None] - ext[None]).abs().amax(-1)  # (L, L)
    i, j = torch.triu_indices(len(models), len(models), 1, device=device)
    keep = gap[i, j] <= MAX_GAP
    i, j = i[keep], j[keep]
    print(f"{len(i)} pairs within {MAX_GAP} mm of size", flush=True)
    t0 = time.time()
    with torch.no_grad():
        dist = pair_distances(query, dense, i, j, chunk)
        floor = torch.cat([nearest_mean(query[k:k + chunk], dense[k:k + chunk]) for k in range(0, len(query), chunk)])
    print(f"distances in {time.time() - t0:.0f} s", flush=True)
    return {"names": np.array([m.name for m in models]), "extents_mm": ext.cpu().numpy(),
            "floor_mm": floor.cpu().numpy(), "i": i.int().cpu().numpy(), "j": j.int().cpu().numpy(),
            "chamfer_mm": dist.cpu().numpy(), "gap_mm": gap[i, j].cpu().numpy(), "max_gap_mm": np.float32(MAX_GAP)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=16)
    args = ap.parse_args()
    set_title("gso_shapes")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **shape_distances(args.data, args.device, chunk=args.chunk))
