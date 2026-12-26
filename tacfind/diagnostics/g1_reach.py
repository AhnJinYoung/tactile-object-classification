"""Where can the seated G1's right hand work on tables of different heights and distances? (CPU MuJoCo collisions,
batched IK on the torch device.) Sets the table distance, height range and object zone of the G1 scene.

A table point counts as reached when the grasp centre gets to both `LEVELS` above it (grasp, lift) with the palm facing
down or tilted at most 40 degrees (any heading) and nothing touches: arm and hand against table, thighs, torso, left
arm and chair; with a free waist also the torso against table and thighs (the left arm, which then moves with the torso,
is left out). Objects are not considered. Run through `python -m tacfind.diagnostics.g1_scene reach`.
"""

from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
import torch

from tacfind.envs.scene import ROBOT, STATIC
from tacfind.robots.arm_ik import ArmIK
from tacfind.robots.g1_revo2 import HAND_HOME, Scene, build_spec, start

STEP = 0.05  # m, grid of table points
XS, YS = np.arange(0.15, 1.001, STEP), np.arange(-0.65, 0.351, STEP)  # world frame, m
EDGES = (0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.42, 0.47)  # near table edge, m
LEVELS = (0.04, 0.15)  # grasp centre above the table, m
TILTS = {"flat": (0.0,) * 8, "tilted": (20.0, 40.0)}  # palm tilts, deg (each in 8 directions; flat: more starts)
SEEDS, TRIES = 8, 40  # IK starts per palm direction; collision checks per point
CLEAR = 0.01  # m kept between the table and the parts of the robot that never move


def search_model(root: Path, waist: bool) -> tuple[mujoco.MjModel, list[int]]:
    """The scene with its table replaced by one mocap table top per entry of `EDGES`; returns their geom ids."""
    spec = build_spec(root, Scene(waist_free=waist))
    for geom in [g for g in spec.geoms if g.name.startswith("table")]:
        spec.delete(geom)
    for i, edge in enumerate(EDGES):
        body = spec.worldbody.add_body(name=f"top{i}", mocap=True)
        body.add_geom(name=f"top{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, 1.0, 0.015],
                      pos=[edge + 0.5, 0, -0.015], contype=STATIC, conaffinity=ROBOT)
    m = spec.compile()
    return m, [m.geom(f"top{i}").id for i in range(len(EDGES))]


def edge_fits(m: mujoco.MjModel, tops: list[int], heights: np.ndarray) -> np.ndarray:
    """(H, E) bool: the table top stays `CLEAR` away from legs, torso, left arm and chair at this height and edge."""
    d = start(m)
    still = [g for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]] == 0 and g not in tops
             and m.geom_contype[g] and m.geom(g).name != "floor"]
    out = np.ones((len(heights), len(tops)), bool)
    for h, z in enumerate(heights):
        d.mocap_pos[:, 2] = z
        mujoco.mj_kinematics(m, d)
        for e, top in enumerate(tops):
            out[h, e] = all(mujoco.mj_geomDistance(m, d, top, g, CLEAR, None) >= CLEAR for g in still)
    return out


def candidates(m: mujoco.MjModel, waist: bool, z: float, tilts: tuple, device: str) -> list[np.ndarray]:
    """IK solutions for the grasp centre at height z over every grid point: XS x YS arrays (K, J)."""
    ik = ArmIK(m, waist, device)
    turns = np.arange(8) * np.pi / 4 if any(tilts) else [0.0]
    normals = [(np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)) for t in np.radians(tilts) for a in turns]
    k, n_pts = len(normals) * SEEDS, len(XS) * len(YS)
    grid = np.stack(np.meshgrid(XS, YS, [z], indexing="ij"), -1).reshape(-1, 3)
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
    goal = t(grid).repeat_interleave(k, 0)
    normal = t(normals).repeat_interleave(SEEDS, 0).repeat(n_pts, 1)
    gen = torch.Generator(device).manual_seed(0)
    u = torch.rand(len(goal), len(ik.joints), generator=gen, device=device)
    centre, spread = torch.zeros_like(ik.lo), 0.5 * (ik.hi - ik.lo)
    if waist:
        spread[:3] = 0.2  # start near upright
    q, ok = ik.solve(goal, normal, torch.clamp(centre + (2 * u - 1) * spread, ik.lo, ik.hi))
    q, ok = q.reshape(n_pts, k, -1).cpu().numpy(), ok.reshape(n_pts, k).cpu().numpy()
    return [q[i][ok[i]] for i in range(n_pts)]


def clear_edges(root: Path, waist: bool, z_table: float, points: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Which tables the solutions of each point clear: (P, E) bool, and (M, J) the solutions that cleared any."""
    m, tops = search_model(root, waist)
    d = start(m, hand=HAND_HOME)
    d.mocap_pos[:, 2] = z_table
    adr = [m.joint(j).qposadr[0] for j in ArmIK(m, waist).joints]
    index = {g: e for e, g in enumerate(tops)}
    out, kept = np.zeros((len(points), len(tops)), bool), []
    for p, solutions in enumerate(points):
        for q in solutions[:: max(1, len(solutions) // TRIES)]:
            d.qpos[adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_collision(m, d)
            free = np.ones(len(tops), bool)
            for a, b in d.contact.geom[d.contact.dist < 0]:
                hit = index.get(int(a), index.get(int(b)))
                free[slice(None) if hit is None else hit] = False
            if (free & ~out[p]).any():
                kept.append(q)
                out[p] |= free
            if out[p].all():
                break
    return out, np.array(kept)


def reach_maps(root: Path, waist: bool, heights: np.ndarray, device: str, workers: int = 3) -> dict[str, np.ndarray]:
    """Bool maps (H, E, X, Y) of the points reached at all (`reach`), with the palm straight down (`flat`) and tilted
    by 20 to 40 degrees in some direction (`tilted`); fits (H, E) of `edge_fits`; q (M, J) collision-free poses, rad."""
    m, tops = search_model(root, waist)
    jobs = [(root, waist, z, candidates(m, waist, z + level, tilts, device))
            for z in heights for level in LEVELS for tilts in TILTS.values()]
    with get_context("spawn").Pool(workers) as pool:
        results = pool.starmap(clear_edges, jobs, chunksize=1)
    maps = np.stack([r[0] for r in results]).reshape(len(heights), len(LEVELS), 2, len(XS), len(YS), len(tops))
    maps = np.moveaxis(maps, -1, 3)  # (H, L, 2, E, X, Y); both levels count, each with any allowed tilt
    return dict(reach=maps.any(2).all(1), flat=maps[:, :, 0].all(1), tilted=maps[:, :, 1].all(1),
                fits=edge_fits(m, tops, heights), q=np.concatenate([r[1] for r in results if len(r[1])]))


def zone_share(maps: np.ndarray, centre: tuple, size: tuple) -> np.ndarray:
    """Share of reached points inside the zone (centre, size: (x, y) m) for maps (..., X, Y)."""
    x, y = (np.abs(v - c) <= s / 2 + 1e-6 for v, c, s in zip((XS, YS), centre, size))
    return maps[..., x, :][..., y].mean((-2, -1))


def best_window(reach: np.ndarray, edge: float, size: tuple[float, float], margin: float = 0.05) -> tuple:
    """Best place of a zone `size` (x, y) m on a reach map (X, Y): its share of reached points and centre (x, y), m."""
    nx, ny = (round(s / STEP) + 1 for s in size)
    first = int(np.argmax(XS >= edge + margin - 1e-6))
    best = (-1.0, 0.0, 0.0)
    for i in range(first, len(XS) - nx + 1):
        for j in range(len(YS) - ny + 1):
            share = reach[i:i + nx, j:j + ny].mean()
            best = max(best, (share, (XS[i] + XS[i + nx - 1]) / 2, (YS[j] + YS[j + ny - 1]) / 2))
    return best


def largest_zone(reach: np.ndarray, edge: float, share: float = 0.98) -> tuple:
    """Largest zone with at least `share` of its points reached: (area m2, (size x, y), centre (x, y)), m."""
    out = (0.0, (0.0, 0.0), (0.0, 0.0))
    for nx in range(2, len(XS)):
        for ny in range(2, len(YS)):
            size = ((nx - 1) * STEP, (ny - 1) * STEP)
            if size[0] * size[1] > out[0] and (w := best_window(reach, edge, size))[0] >= share:
                out = (size[0] * size[1], size, w[1:])
    return out


def common_zone(reach: np.ndarray, heights: np.ndarray, band: tuple, edge: float) -> tuple[tuple, tuple]:
    """Centre and size (x, y), m, of the largest zone reached at every height of `band` (first to last); reach: maps
    (H, X, Y) of one table edge."""
    _, size, centre = largest_zone(reach[(heights >= band[0]) & (heights <= band[-1])].all(0), edge)
    return centre, size
