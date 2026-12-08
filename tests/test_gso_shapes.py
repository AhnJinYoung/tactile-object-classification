"""GSO shape distances (tacfind.report.gso_shapes) and shape groups (gso_groups) on synthetic shapes: a rotated box
matches itself, a box and a sphere do not, a box scaled 1.3x is not grouped with it. Light: CPU, small clouds."""

import numpy as np
import torch

from tacfind.report import gso_groups as gg
from tacfind.report import gso_shapes as gs

BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def box(sides: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (8, 3) m and triangles of an axis-aligned box."""
    v = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * np.array(sides)
    return v, BOX_FACES


def sphere(radius: float, n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of a UV sphere (m)."""
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, n, endpoint=False), indexing="ij")
    v = radius * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1], np.roll(idx, -1, 1)[:-1], idx[1:], np.roll(idx, -1, 1)[1:]
    return v, np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)])


def rotated(mesh: tuple[np.ndarray, np.ndarray], seed: int) -> tuple[np.ndarray, np.ndarray]:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return mesh[0] @ (q * np.sign(np.linalg.det(q))).T + 0.3, mesh[1]


def clouds(meshes: list, n_query: int = 512, n_dense: int = 8192) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    rng = np.random.default_rng(0)
    out = [gs.principal_frame(1000 * gs.surface_points(*m, n_dense, rng), 1000 * gs.surface_points(*m, n_query, rng))
           for m in meshes]
    query = torch.tensor(np.stack([o[0][1] for o in out]), dtype=torch.float32)
    dense = torch.tensor(np.stack([o[0][0] for o in out]), dtype=torch.float32)
    return query, dense, np.stack([o[1] for o in out])


def test_distances_rotated_box_sphere_scaled():
    base = box((0.08, 0.05, 0.03))
    meshes = [base, rotated(base, 1), sphere(0.03), (base[0] * 1.3, base[1])]
    query, dense, ext = clouds(meshes)
    np.testing.assert_allclose(ext[0], [80, 50, 30], atol=3)  # PCA axes of a sample: slightly off the faces
    np.testing.assert_allclose(ext[1], ext[0], atol=3)  # extents do not depend on the pose
    i, j = torch.tensor([0, 0, 0]), torch.tensor([1, 2, 3])
    same, ball, scaled = gs.pair_distances(query, dense, i, j).tolist()
    floor = gs.nearest_mean(query, dense)
    assert same < 2 * floor.max() and same < 1.5, same
    assert ball > 5, ball  # a 60 mm ball inside an 80 x 50 x 30 mm box
    assert scaled > 4, scaled  # 1.3x: 24 / 15 / 9 mm longer sides


def test_complete_linkage_does_not_chain():
    d = gg.pair_matrix(4, np.array([0, 1, 0, 0, 1, 2]), np.array([1, 2, 2, 3, 3, 3]),
                       np.array([3.0, 3.5, 6.0, 9.0, 9.0, 9.0]))  # 0 ~ 1 ~ 2, but 0 and 2 are 6 mm apart
    merges = gg.complete_linkage(d, 8.0)
    assert gg.cut(merges, 4, 4.0) == [[0, 1], [2], [3]]
    assert gg.cut(merges, 4, 8.0) == [[0, 1, 2], [3]]
    assert gg.cut(merges, 4, 2.0) == [[0], [1], [2], [3]]


def test_shape_groups_page_data(tmp_path):
    names = ["box_a", "box_b", "box_c", "ball", "far"]
    i, j = np.array([0, 0, 1, 0, 1, 2, 3]), np.array([1, 2, 2, 3, 3, 3, 4])  # "far" only compared with "ball"
    np.savez(tmp_path / "shapes.npz", names=np.array(names), extents_mm=np.array([[80, 50, 30]] * 4 + [[300, 9, 9]]),
             floor_mm=np.full(5, 0.7), i=i, j=j, chamfer_mm=np.array([1.0, 1.5, 2.5, 7.0, 7.0, 7.0, 1.0]),
             gap_mm=np.array([1.0, 2.0, 3.0, 10.0, 10.0, 10.0, 20.0]), max_gap_mm=np.float32(50))
    page = ["far", "ball", "box_a", "box_b", "box_c", "not_in_port"]
    out = gg.shape_groups(tmp_path / "shapes.npz", page)
    for level in out["groups"].values():  # every measured object in exactly one group
        assert sorted(k for g in level for k in g["members"]) == [0, 1, 2, 3, 4]
    big = out["groups"]["4"][0]
    assert big["members"] == [2, 3, 4] and big["rep"] == 2  # box_a: the medoid, listed first
    assert big["spread_mm"] == 2.5 and big["size_mm"][0] == [80, 80]
    assert [len(g["members"]) for g in out["groups"]["2"]] == [2, 1, 1, 1]
    assert out["extents_mm"][5] is None and out["pairs"] == 7
    # ball and far: surfaces 1 mm apart but one side 20 mm longer: apart up to 6 mm (20 > 3 x 6), alike at 8 mm
    assert [0, 1] not in [sorted(g["members"]) for g in out["groups"]["6"]]
    assert [0, 1] in [sorted(g["members"]) for g in out["groups"]["8"]]
