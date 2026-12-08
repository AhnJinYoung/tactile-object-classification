"""Part labels of surface points (`configs/objects/gso67_parts.yaml`): a short per-object rule of regions in the
object's normalised bounding box and / or texture colour, first match wins, else the first part. Used by
`tacfind.assets.build` for the cloud, and (through `nearest`) for the voxels and collision pieces.

A region is a dict: `part` (name) and any of `x`, `y`, `z`: [lo, hi] (fraction of the object's extent along that mesh
axis, 0 = min, 1 = max), `rgb`: [r, g, b] with `tol` (Euclidean distance in 0-255 units), `luma`: [lo, hi] (0-255,
Rec. 601). All given conditions must hold.
"""

import numpy as np
import torch

AXES = {"x": 0, "y": 1, "z": 2}


def nearest(query: np.ndarray, ref: np.ndarray, chunk: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Index into `ref` (m, 3) and distance of each `query` (n, 3) point's nearest neighbour (exact, chunked)."""
    r = torch.as_tensor(ref, dtype=torch.float32)
    idx, dist = [], []
    for q in torch.as_tensor(query, dtype=torch.float32).split(chunk):
        d, i = torch.cdist(q, r).min(1)
        idx.append(i), dist.append(d)
    return torch.cat(idx).numpy(), torch.cat(dist).numpy().astype(float)


def region_mask(xyz: np.ndarray, rgb: np.ndarray, region: dict) -> np.ndarray:
    """(n,) bool: the points inside one region."""
    lo, hi = xyz.min(0), xyz.max(0)
    t = (xyz - lo) / np.maximum(hi - lo, 1e-9)
    mask = np.ones(len(xyz), bool)
    for key, axis in AXES.items():
        if key in region:
            mask &= (t[:, axis] >= region[key][0]) & (t[:, axis] <= region[key][1])
    c = rgb.astype(float)
    if "rgb" in region:
        mask &= np.linalg.norm(c - np.asarray(region["rgb"], float), axis=1) <= region["tol"]
    if "luma" in region:
        luma = c @ [0.299, 0.587, 0.114]
        mask &= (luma >= region["luma"][0]) & (luma <= region["luma"][1])
    return mask


def assign_parts(xyz: np.ndarray, rgb: np.ndarray, parts: list[str], rule: list[dict], smooth: int = 8) -> np.ndarray:
    """Part index (n,) of every point.

    Args:
        xyz: (n, 3) m, mesh frame.
        rgb: (n, 3) uint8 texture colour.
        parts: part names; index 0 is the default.
        rule: regions (see the module docstring), first match wins.
        smooth: when a region tests colour, each label is replaced by the majority of its `smooth` nearest
            neighbours (texture noise would otherwise speckle the parts); 0 turns it off.
    """
    label = np.zeros(len(xyz), int)
    free = np.ones(len(xyz), bool)
    for region in rule:
        hit = free & region_mask(xyz, rgb, region)
        label[hit], free = parts.index(region["part"]), free & ~hit
    if smooth and any("rgb" in r or "luma" in r for r in rule):
        p = torch.as_tensor(xyz, dtype=torch.float32)
        knn = torch.cdist(p, p).topk(smooth + 1, largest=False).indices.numpy()
        votes = np.apply_along_axis(np.bincount, 1, label[knn], minlength=len(parts))
        label = votes.argmax(1)
    return label
