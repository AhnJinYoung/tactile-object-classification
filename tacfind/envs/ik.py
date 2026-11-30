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


def solve_lattice(env, tilt: float = 0.0) -> tuple[list, np.ndarray]:
    """Arm joint angles reaching each tcp position of a lattice over the zone, tcp orientation = home tilted by `tilt`
    (cached on the env: the explorer and the start pose share the straight-down lattice).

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
    rot_home = d.site_xmat[env.tcp_site].reshape(3, 3)
    rot_goal = tilt_rotation(tilt, rot_home) @ rot_home
    half = np.asarray(env.cfg.zone.size) / 2 + cfg.lattice_margin
    axes = [np.linspace(c - h, c + h, n) for c, h, n in zip(env.cfg.zone.center, half, cfg.lattice[:2])]
    axes.append(np.linspace(*cfg.z_range, cfg.lattice[2]))
    q_arm, dofs = env.qadr[:N_ARM].cpu().numpy(), env.vadr[:N_ARM].cpu().numpy()
    lo, hi = env.q_lo[:N_ARM].cpu().numpy(), env.q_hi[:N_ARM].cpu().numpy()
    out = np.zeros((*cfg.lattice, 6))
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for ix, x in enumerate(axes[0]):
        for iy, y in enumerate(axes[1]):
            d.qpos[q_arm] = env.q_home[:N_ARM].cpu().numpy()
            for iz, z in enumerate(axes[2]):
                for _ in range(200):
                    mujoco.mj_kinematics(m, d)
                    mujoco.mj_comPos(m, d)
                    rot = d.site_xmat[env.tcp_site].reshape(3, 3)
                    err = np.concatenate([np.array([x, y, z]) - d.site_xpos[env.tcp_site],
                                          0.5 * np.cross(rot, rot_goal, axis=0).sum(1)])  # small-angle rotation error
                    mujoco.mj_jacSite(m, d, jacp, jacr, env.tcp_site)
                    jac = np.vstack([jacp[:, dofs], jacr[:, dofs]])
                    dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), np.clip(err, -0.05, 0.05))
                    d.qpos[q_arm] = np.clip(d.qpos[q_arm] + dq, lo, hi)
                    if np.linalg.norm(err) < 1e-4:
                        break
                out[ix, iy, iz] = d.qpos[q_arm]
    cache[tilt] = axes, out
    return axes, out


def lattice_q(axes: list[torch.Tensor], q_lattice: torch.Tensor, p: torch.Tensor,
              which: torch.Tensor | None = None) -> torch.Tensor:
    """Trilinear interpolation of lattice joint angles.

    Args:
        axes: 3 lattice coordinate tensors (x, y, z), m. q_lattice: (L, nx, ny, nz, 6) joint angles of L lattices.
        p: (N, 3) tcp positions, base frame, m (clamped to the lattice). which: (N,) long lattice index (None = 0).
    Returns:
        (N, 6) arm joint angles, rad.
    """
    corner, frac = [], []
    for k, ax in enumerate(axes):
        u = ((p[:, k] - ax[0]) / (ax[1] - ax[0])).clamp(0, len(ax) - 1 - 1e-4)
        corner.append(u.floor().long())
        frac.append(u - u.floor())
    which = torch.zeros(len(p), dtype=torch.long, device=p.device) if which is None else which
    out = 0.0
    for c in np.ndindex(2, 2, 2):
        w = torch.ones_like(p[:, 0])
        for k in range(3):
            w = w * (frac[k] if c[k] else 1 - frac[k])
        out = out + w[:, None] * q_lattice[which, corner[0] + c[0], corner[1] + c[1], corner[2] + c[2]]
    return out
