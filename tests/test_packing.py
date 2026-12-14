"""Shelf packing of the settled-state bank (`tacfind/envs/packing.py`): resting faces are proper rotations with the
named box axis down, and packed footprints stay inside the zone, apart by the finger clearance. Light (torch on the
CPU, no simulator)."""

from types import SimpleNamespace

import numpy as np
import torch

from tacfind.envs.packing import ShelfPacker, rest_frames


def box_cloud(ext: np.ndarray, rng: np.random.Generator, n: int = 512) -> np.ndarray:
    """(n, 6) points on the surface of a box of full extents `ext`, randomly rotated; normals unused (zeros)."""
    p = (rng.random((n, 3)) - 0.5) * ext
    axis = rng.integers(0, 3, n)
    p[np.arange(n), axis] = np.sign(p[np.arange(n), axis]) * ext[axis] / 2
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return np.concatenate([p @ q.T, np.zeros((n, 3))], 1)


def fake_env(exts: list, n: int = 64, k: int = 6, zone=((-0.55, 0.0), (0.40, 1.05))):
    rng = np.random.default_rng(0)
    clouds = torch.as_tensor(np.stack([box_cloud(np.asarray(e), rng) for e in exts]), dtype=torch.float32)
    gen = torch.Generator().manual_seed(0)
    env = SimpleNamespace(device="cpu", gen=gen, clouds=clouds, table_z=0.0,
                          cfg=SimpleNamespace(zone=SimpleNamespace(center=zone[0], size=zone[1]),
                                              objects=SimpleNamespace(packing_gap=0.03, yaw_jitter=15.0)))
    env.active = torch.stack([torch.randperm(len(exts), generator=gen)[:k] for _ in range(n)])
    env.slot_valid = torch.ones(n, k, dtype=torch.bool)
    env.lib_of = lambda a: a
    return env


def test_rest_frames_are_rotations_with_a_box_face_down():
    rng = np.random.default_rng(1)
    rot, area = rest_frames(np.stack([box_cloud(np.array([0.2, 0.1, 0.05]), rng)[:, :3]]))
    assert np.allclose(np.linalg.det(rot), 1.0, atol=1e-6)
    heights = sorted({round(float(np.ptp(box_cloud(np.array([0.2, 0.1, 0.05]), np.random.default_rng(1))[:, :3]
                                         @ r.T, axis=0)[2]), 2) for r in rot[0]})
    assert heights == [0.05, 0.1, 0.2] and np.isclose(area[0].max(), 0.2 * 0.1, rtol=0.1)


def test_shelf_packing_keeps_footprints_apart_and_inside_the_zone():
    exts = [[0.42, 0.30, 0.04], [0.30, 0.20, 0.10], [0.15, 0.08, 0.06], [0.06] * 3, [0.20, 0.05, 0.05],
            [0.12, 0.12, 0.20], [0.08, 0.05, 0.03]]
    env = fake_env(exts)
    xy, z, quat = ShelfPacker(env).place(torch.ones(64, dtype=torch.bool))
    assert torch.allclose(quat.norm(dim=-1), torch.ones(1), atol=1e-5)
    lo, hi = torch.tensor([-0.75, -0.525]), torch.tensor([-0.35, 0.525])
    boxes = []
    for i in range(64):
        rects = []
        for j in torch.nonzero(env.slot_valid[i])[:, 0].tolist():
            w, x, y, zq = quat[i, j].tolist()
            r = torch.tensor([[1 - 2 * (y * y + zq * zq), 2 * (x * y - zq * w), 2 * (x * zq + y * w)],
                              [2 * (x * y + zq * w), 1 - 2 * (x * x + zq * zq), 2 * (y * zq - x * w)],
                              [2 * (x * zq - y * w), 2 * (y * zq + x * w), 1 - 2 * (x * x + y * y)]])
            p = env.clouds[env.active[i, j], :, :3] @ r.T
            assert abs(float(p[:, 2].min() + z[i, j])) < 0.006  # lowest point 5 mm above the table
            p = p[:, :2] + xy[i, j]
            assert (p.min(0).values >= lo - 1e-4).all() and (p.max(0).values <= hi + 1e-4).all()
            rects.append((p.min(0).values, p.max(0).values))
        for a in range(len(rects)):
            for b in range(a):
                apart = (rects[a][0] - rects[b][1]).max().item(), (rects[b][0] - rects[a][1]).max().item()
                assert max(apart) >= 0.03 - 1e-4
        boxes.append(len(rects))
    assert min(boxes) >= 2 and np.mean(boxes) > 4  # the largest-first shelves fit most of six objects
