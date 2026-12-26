"""Inverse kinematics of the tcp over the object zone: lattices of arm joint angles solved once on the CPU and
interpolated trilinearly on the device. Used by the scripted explorer (`explorer.py`) and by the env's random hand
start pose (`BinEnv`, `start.random`); the palm frame helpers also serve the lift check (`grasp_check.py`).
"""

import mujoco
import numpy as np
import torch

N_ARM = 6


def palm_frame(rot_tcp: np.ndarray) -> np.ndarray:
    """Palm frame (3, 3) of a fingers-down tcp rotation (3, 3), base frame: columns = palm normal (the tcp x axis,
    horizontal), lateral (up x normal), up. Offsets in this frame turn with the hand (`arm_home` sets its yaw)."""
    normal = rot_tcp[:, 0] * [1.0, 1.0, 0.0]
    normal /= np.linalg.norm(normal)
    up = np.array([0.0, 0.0, 1.0])
    return np.column_stack([normal, np.cross(up, normal), up])


def tilt_rotation(tilt: float, rot_tcp: np.ndarray) -> np.ndarray:
    """Rotation (3, 3), base frame, by `tilt` rad about the horizontal axis normal x up of a fingers-down tcp rotation
    `rot_tcp` (3, 3) (negative: the palm turns to the floor)."""
    quat, rot = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat, -palm_frame(rot_tcp)[:, 1], tilt)
    mujoco.mju_quat2Mat(rot, quat)
    return rot.reshape(3, 3)


def height_range(cfg) -> tuple[float, float]:
    """Range of the table height above the nominal table, m (`randomize.table_height`, table_height.py); (0, 0): off."""
    r = getattr(cfg, "randomize", None)
    lo, hi = getattr(r, "table_height", None) or (0.0, 0.0)
    return (float(lo), float(hi)) if r is not None and getattr(r, "enabled", True) else (0.0, 0.0)


def lean_range(cfg) -> tuple[float, float, float]:
    """Largest lean (pitch and roll each, rad), turn (yaw, rad) and shift (x and y each, m) of the robot against the
    table (`randomize.real`, table_height.py); (0, 0, 0): off."""
    r = getattr(cfg, "randomize", None)
    real = getattr(r, "real", None)
    if real is None or not real.enabled or not getattr(r, "enabled", True):
        return 0.0, 0.0, 0.0
    return float(np.radians(real.lean)), float(np.radians(real.turn)), float(real.shift)


def lean_drift(env) -> np.ndarray:
    """How far a lean, turn and shift can move a spot of the work space in the robot's base frame: (3,) along x, y, z, m
    (0: off). The lattices reach this much farther."""
    (lean, turn, shift), cfg = np.sin(lean_range(env.cfg)), env.cfg  # sin(shift) ~ shift
    if not (lean or turn or shift):
        return np.zeros(3)
    x, y = np.abs(cfg.zone.center) + np.asarray(cfg.zone.size) / 2  # the farthest spot from the base
    z = abs(cfg.table.top_z + cfg.explorer.z_range[1] + height_range(cfg)[1] - env.mjm.body("base").pos[2])
    return np.array([shift + turn * y + lean * z, shift + turn * x + lean * z, lean * (x + y)])


def solve_lattice(env, tilt: float = 0.0) -> tuple[list, np.ndarray]:
    """Arm joint angles reaching each tcp position of a lattice over the zone, tcp orientation = home tilted by `tilt`
    (cached on the env: the explorer and the start pose share the straight-down lattice). Base frame. With random table
    heights the z axis covers every height at the same spacing, each column is solved from the home height upwards and
    downwards (one IK branch), and `env.ik_clear[tilt]` (nx-1, ny-1, nz-1) holds per cell the highest table top, m, that
    the arm links clear in it (`arm_clearance`; -inf: the arm does not reach the cell).

    Returns:
        axes: 3 coordinate arrays (x, y, z) of the lattice, m.
        q: (nx, ny, nz, 6) arm joint angles, rad (damped least squares, warm-started from the previous point).
    """
    cache = env.__dict__.setdefault("ik_lattices", {})
    if tilt in cache:
        return cache[tilt]
    cfg, m = env.cfg.explorer, env.mjm
    d = mujoco.MjData(m)
    d.qpos[:] = env.qpos0.cpu().numpy()
    mujoco.mj_kinematics(m, d)
    rot_home, z_home = d.site_xmat[env.tcp_site].reshape(3, 3), d.site_xpos[env.tcp_site, 2]
    rot_goal = tilt_rotation(tilt, rot_home) @ rot_home
    drift = lean_drift(env)
    half = np.asarray(env.cfg.zone.size) / 2 + cfg.lattice_margin + drift[:2]
    axes = [np.linspace(c - h, c + h, n) for c, h, n in zip(env.cfg.zone.center, half, cfg.lattice[:2])]
    (z0, z1), nz, (lo_h, hi_h) = cfg.z_range, cfg.lattice[2], height_range(env.cfg)
    lo_h, hi_h = lo_h - drift[2], hi_h + drift[2]
    heights, edge_x = lo_h != 0 or hi_h != 0, env.cfg.table.edge_x
    edge_x -= np.copysign(drift[0], edge_x)  # the nearest the edge can come to the robot
    if heights:
        nz = int(np.ceil((z1 - z0 + hi_h - lo_h) / ((z1 - z0) / (nz - 1)) - 1e-6)) + 1
    axes.append(np.linspace(z0 + lo_h, z1 + hi_h, nz))
    q_arm, dofs = env.qadr[:N_ARM].cpu().numpy(), env.vadr[:N_ARM].cpu().numpy()
    lo, hi = env.q_lo[:N_ARM].cpu().numpy(), env.q_hi[:N_ARM].cpu().numpy()
    q_home = env.q_home[:N_ARM].cpu().numpy()
    out = np.zeros((len(axes[0]), len(axes[1]), nz, 6))
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def error(p) -> np.ndarray:  # position (m) and small-angle rotation error of the current pose
        mujoco.mj_kinematics(m, d)
        rot = d.site_xmat[env.tcp_site].reshape(3, 3)
        return np.concatenate([p - d.site_xpos[env.tcp_site], 0.5 * np.cross(rot, rot_goal, axis=0).sum(1)])

    def solve(p, iterations: int = 200) -> np.ndarray:
        for _ in range(iterations):
            err = error(p)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jacp, jacr, env.tcp_site)
            jac = np.vstack([jacp[:, dofs], jacr[:, dofs]])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), np.clip(err, -0.05, 0.05))
            d.qpos[q_arm] = np.clip(d.qpos[q_arm] + dq, lo, hi)
            if np.linalg.norm(err) < 1e-4:
                break
        return d.qpos[q_arm].copy()

    def reached(p, tol_p: float, tol_r: float) -> bool:
        err = error(p)
        return np.linalg.norm(err[:3]) < tol_p and np.linalg.norm(err[3:]) < tol_r

    ok, clear, links = np.ones(out.shape[:3], bool), np.zeros(out.shape[:3]), arm_links(m) if heights else []
    mid = int(np.abs(axes[2] - z_home).argmin())
    runs = [range(mid, nz), range(mid - 1, -1, -1)] if heights else [range(nz)]
    for ix, iy in np.ndindex(out.shape[:2]):
        for run in runs:
            d.qpos[q_arm], good = out[ix, iy, mid] if run.step < 0 else q_home, True
            for iz in run:
                p = np.array([axes[0][ix], axes[1][iy], axes[2][iz]])
                out[ix, iy, iz] = solve(p, 200 if good else 30)  # beyond the reach: few more tries
                if heights:
                    good = ok[ix, iy, iz] = reached(p, 5e-3, 0.05)
                    clear[ix, iy, iz] = arm_clearance(m, d, links, edge_x)
    if heights:  # a cell is usable if its corners are solutions and interpolating between them works (one branch)
        cells = np.full(np.array(ok.shape) - 1, -np.inf)
        for c in np.ndindex(cells.shape):
            box = tuple(slice(i, i + 2) for i in c)
            if ok[box].all():
                d.qpos[q_arm] = out[box].reshape(8, 6).mean(0)
                if reached(np.array([axes[k][c[k]:c[k] + 2].mean() for k in range(3)]), 0.02, 0.1):
                    cells[c] = min(clear[box].min(), arm_clearance(m, d, links, edge_x))
        env.__dict__.setdefault("ik_clear", {})[tilt] = cells
    cache[tilt] = axes, out
    return axes, out


def arm_links(m: mujoco.MjModel) -> list[int]:
    """Collision geoms of the moving arm links (capsules and the last cylinder), without the hand."""
    name = lambda g: m.body(int(m.geom_bodyid[g])).name  # noqa: E731
    return [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] > 0
            and not name(g).startswith(("hand/", "obj"))]


def arm_clearance(m: mujoco.MjModel, d: mujoco.MjData, links: list[int], edge_x: float) -> float:
    """Highest table top (base frame, m) that stays below every arm link where the link is over the table (x below the
    near edge `edge_x`), at the current kinematics: a higher table meets the arm, mostly the upper arm at that edge."""
    top = np.inf
    for g in links:
        r, half = m.geom_size[g][:2]
        p = d.geom_xpos[g] + np.linspace(-half, half, 21)[:, None] * d.geom_xmat[g].reshape(3, 3)[:, 2]
        out = np.maximum(0.0, p[:, 0] - edge_x)  # how far each axis point is outside the edge
        near = out < r
        if near.any():
            top = min(top, float((p[near, 2] - np.sqrt(r * r - out[near] ** 2)).min()))
    return top


def _cell(axes: list[torch.Tensor], p: torch.Tensor) -> tuple[list, list]:
    """Lattice cell (3 x (N,) long) of the points p (N, 3), clamped to the lattice, and the fractions inside it."""
    corner, frac = [], []
    for k, ax in enumerate(axes):
        u = ((p[:, k] - ax[0]) / (ax[1] - ax[0])).clamp(0, len(ax) - 1 - 1e-4)
        corner.append(u.floor().long())
        frac.append(u - u.floor())
    return corner, frac


def lattice_clear(axes: list[torch.Tensor], clear: torch.Tensor, p: torch.Tensor,
                  which: torch.Tensor) -> torch.Tensor:
    """(N,) highest table top, m, the arm clears with the tcp at p (N, 3) (base frame) in lattice `which` (N,);
    -inf: out of reach. clear: (L, nx-1, ny-1, nz-1), `env.ik_clear`."""
    (i, j, k), _ = _cell(axes, p)
    return clear[which, i, j, k]


def lattice_q(axes: list[torch.Tensor], q_lattice: torch.Tensor, p: torch.Tensor,
              which: torch.Tensor | None = None) -> torch.Tensor:
    """Trilinear interpolation of lattice joint angles.

    Args:
        axes: 3 lattice coordinate tensors (x, y, z), m. q_lattice: (L, nx, ny, nz, 6) joint angles of L lattices.
        p: (N, 3) tcp positions, base frame, m (clamped to the lattice). which: (N,) long lattice index (None = 0).
    Returns:
        (N, 6) arm joint angles, rad.
    """
    corner, frac = _cell(axes, p)
    which = torch.zeros(len(p), dtype=torch.long, device=p.device) if which is None else which
    out = 0.0
    for c in np.ndindex(2, 2, 2):
        w = torch.ones_like(p[:, 0])
        for k in range(3):
            w = w * (frac[k] if c[k] else 1 - frac[k])
        out = out + w[:, None] * q_lattice[which, corner[0] + c[0], corner[1] + c[1], corner[2] + c[2]]
    return out
