"""Scan surface of a GSO object for the asset build (`tacfind.assets.build`): the textured OBJ, area-uniform surface
points with their face normal and texture colour, and a farthest-point subset. Units: metres, mesh (file) frame.
"""

from pathlib import Path

import numpy as np
from PIL import Image


def read_textured_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vertices (V, 3) m, triangles (F, 3), texture coordinates (T, 2) and per-triangle uv indices (F, 3) of an OBJ
    (polygons fanned; a file without uvs gives an empty (0, 2) array and uv indices of -1)."""
    verts, uvs, faces, fuv = [], [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            verts.append(line.split()[1:4])
        elif line.startswith("vt "):
            uvs.append(line.split()[1:3])
        elif line.startswith("f "):
            corners = [(t.split("/") + [""])[:2] for t in line.split()[1:]]
            idx = [int(c[0]) for c in corners]
            tex = [int(c[1]) if c[1] else 0 for c in corners]
            for k in range(1, len(idx) - 1):
                faces.append((idx[0], idx[k], idx[k + 1]))
                fuv.append((tex[0], tex[k], tex[k + 1]))
    v, f = np.asarray(verts, float), np.asarray(faces, int)
    t, ft = np.asarray(uvs, float).reshape(-1, 2), np.asarray(fuv, int)
    return v, np.where(f > 0, f - 1, f + len(v)), t, np.where(ft > 0, ft - 1, np.where(ft < 0, ft + len(t), -1))


def sample_surface(verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray, fuv: np.ndarray, texture: Image.Image | None,
                   n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """`n` points uniform by area on the mesh.

    Returns:
        {xyz (n, 3) m, normal (n, 3) unit face normals, rgb (n, 3) uint8 texture colour (grey without texture),
        area: total surface area m^2 (0-d)}.
    """
    tri = verts[faces]                                                      # (F, 3, 3)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    f = rng.choice(len(tri), n, p=area / area.sum())
    a, b = rng.uniform(size=(2, n))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    w = np.stack([1 - a - b, a, b], 1)                                      # barycentric (n, 3)
    xyz = np.einsum("nk,nkd->nd", w, tri[f])
    normal = cross[f] / np.maximum(area[f, None], 1e-12)
    rgb = np.full((n, 3), 160, np.uint8)
    if texture is not None and len(uvs) and (fuv[f] >= 0).all():
        uv = np.einsum("nk,nkd->nd", w, uvs[fuv[f]]) % 1.0
        img = np.asarray(texture.convert("RGB"))
        h, wd = img.shape[:2]
        rgb = img[((1 - uv[:, 1]) * (h - 1)).round().astype(int), (uv[:, 0] * (wd - 1)).round().astype(int)]
    return {"xyz": xyz, "normal": normal, "rgb": rgb, "area": np.asarray(area.sum() / 2)}


def farthest_subset(xyz: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Indices (k,) of a farthest-point subset of `xyz` (n, 3), starting from a seeded random point."""
    idx = np.empty(k, int)
    idx[0] = np.random.default_rng(seed).integers(len(xyz))
    dist = np.linalg.norm(xyz - xyz[idx[0]], axis=1)
    for i in range(1, k):
        idx[i] = int(dist.argmax())
        dist = np.minimum(dist, np.linalg.norm(xyz - xyz[idx[i]], axis=1))
    return idx
