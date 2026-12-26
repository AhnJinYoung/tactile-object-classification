"""Reachability of the table top (CPU MuJoCo, no objects): where can the tcp work with the fingers down and with the
tilted pinch, from the touch height up to the pull height, inside the policy's joint box (`arm_range`)?

Not part of the training pipeline: it sets the object zone of a scene config. A lattice of tcp positions covers the
table (`--step` m apart, heights from `explorer.descend_min_z` to `explorer.pull_z`); each column is solved by the
env's own IK (`envs/ik.py`, warm-started from home as the env does) for both orientations. A point is reachable when
the IK error is below 5 mm / 0.05 rad and no arm or hand link touches the table, at every height and in both
orientations. Writes `reach.npz` (lattice axes and the reachable mask) and a top view `reach_map.png` with the old and
the configured zone.
    python -m tacfind.diagnostics.reach_map --out runs/reach [--zone gso67]
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf

from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.ik import solve_lattice, tilt_rotation
from tacfind.envs.scene import HAND, build_scene
from tacfind.robots.description import robot_of

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OLD_ZONE = ((-0.625, -0.05), (0.45, 0.60))  # centre, size (x, y) of the YCB zone, m


def robot_env(cfg) -> SimpleNamespace:
    """The fields `solve_lattice` reads from a `BinEnv`, for the robot and table alone."""
    m = build_scene(cfg, (REPO / cfg.assets).resolve(), [])
    robot = robot_of(cfg)
    jnt = m.actuator_trnid[:robot.n_arm, 0]
    home = np.asarray(cfg.arm_home)
    lo = np.maximum(m.jnt_range[jnt, 0], home - cfg.arm_range)
    hi = np.minimum(m.jnt_range[jnt, 1], home + cfg.arm_range)
    qpos0 = m.qpos0.copy()
    qpos0[m.jnt_qposadr[jnt]] = home
    t = lambda x: torch.as_tensor(np.asarray(x))  # noqa: E731
    return SimpleNamespace(cfg=cfg, mjm=m, robot=robot, n_arm=robot.n_arm, qpos0=t(qpos0),
                           tcp_site=m.site(f"{HAND}tcp").id,
                           qadr=t(m.jnt_qposadr[jnt]), vadr=t(m.jnt_dofadr[jnt]), q_lo=t(lo), q_hi=t(hi),
                           q_home=t(home))


def check(env, axes: list, q: np.ndarray, tilt: float) -> np.ndarray:
    """(nx, ny, nz) bool: the lattice joint angles q put the tcp at its point and orientation, table untouched."""
    m, d = env.mjm, mujoco.MjData(env.mjm)
    d.qpos[:] = env.qpos0.numpy()
    mujoco.mj_kinematics(m, d)
    rot_home = d.site_xmat[env.tcp_site].reshape(3, 3).copy()
    rot_goal = tilt_rotation(tilt, rot_home) @ rot_home
    table = m.geom("table").id
    arm = np.array([b > 0 and not m.body(int(b)).name.startswith(HAND) for b in m.geom_bodyid])  # the hand may
    ok, fails = np.zeros(q.shape[:3], bool), [0, 0]
    for idx in np.ndindex(*q.shape[:3]):
        d.qpos[env.qadr.numpy()] = q[idx]
        mujoco.mj_forward(m, d)
        p = np.array([axes[k][idx[k]] for k in range(3)])
        rot = d.site_xmat[env.tcp_site].reshape(3, 3)
        err_p = np.linalg.norm(p - d.site_xpos[env.tcp_site])
        err_r = np.linalg.norm(0.5 * np.cross(rot, rot_goal, axis=0).sum(1))
        hit = any(  # touch the table (fingertips at the touch height)
            table in g and arm[g].any() for g in d.contact.geom[:d.ncon])
        ok[idx] = err_p < 0.005 and err_r < 0.05 and not hit
        fails[0] += err_p >= 0.005 or err_r >= 0.05
        fails[1] += hit
    print(f"tilt {tilt:+.2f}: {fails[0]} IK misses, {fails[1]} arm-table contacts of {ok.size} lattice points")
    return ok


def reach(cfg, step: float) -> tuple[list, np.ndarray]:
    """Reachable (nx, ny) mask over the table top (both orientations, every height); returns (axes, mask)."""
    t, ex = cfg.table, cfg.explorer
    x0, x1, y = t.edge_x - t.size[0], t.edge_x, t.size[1] / 2
    nx, ny = round((x1 - x0) / step) + 1, round(2 * y / step) + 1
    cfg.zone = SimpleNamespace(center=[(x0 + x1) / 2, 0.0], size=[x1 - x0, 2 * y])
    ex.lattice_margin, ex.z_range = 0.0, [ex.descend_min_z, ex.pull_z]
    ex.lattice = [nx, ny, 6]
    env = robot_env(cfg)
    mask = np.ones((nx, ny), bool)
    for tilt in (0.0, ex.grasp_tilt):
        axes, q = solve_lattice(env, tilt)
        ok = check(env, axes, q, tilt)
        print(f"tilt {tilt:+.2f}: reachable share per tcp height", dict(zip(axes[2].round(3), ok.mean((0, 1)).round(2))))
        mask &= ok.all(2)
    return axes, mask


def plot(cfg, axes: list, mask: np.ndarray, zone, out: Path) -> None:
    """Top view: table, robot base, reachable lattice points, the old zone and `zone` (centre, size)."""
    t = cfg.table
    fig, ax = plt.subplots(figsize=(7, 12))
    ax.add_patch(plt.Rectangle((t.edge_x - t.size[0], -t.size[1] / 2), *t.size, color="#c8b49a", zorder=0))
    xx, yy = np.meshgrid(axes[0], axes[1], indexing="ij")
    ax.scatter(xx[mask], yy[mask], s=14, c="#2a7", label="reachable (both orientations, all heights)")
    ax.scatter(xx[~mask], yy[~mask], s=14, c="#c33", marker="x", label="not reachable")
    for (c, s), col, name in ((OLD_ZONE, "#333", "old zone (YCB)"), (zone, "#15c", "new zone")):
        if c is not None:
            ax.add_patch(plt.Rectangle((c[0] - s[0] / 2, c[1] - s[1] / 2), *s, fill=False, ec=col, lw=2.5,
                                       label=f"{name} {s[0]:.2f} x {s[1]:.2f} m"))
    ax.add_patch(plt.Circle((0, 0), 0.09, color="#555", label="robot base"))
    ax.set_aspect("equal"), ax.set_xlabel("x, m (away from the robot: -)"), ax.set_ylabel("y, m")
    ax.legend(loc="upper right", fontsize=9), ax.set_title("Reachable table top (UR10e + Sharpa Wave)")
    fig.savefig(out, dpi=110, bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/reach"))
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--zone", default="", help="object_set config whose zone to draw (e.g. gso67)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    raw = OmegaConf.load(REPO / "configs/env/bin.yaml")
    if a.zone:
        raw = OmegaConf.merge(raw, OmegaConf.load(REPO / f"configs/object_set/{a.zone}.yaml"))
    cfg = plain(OmegaConf.to_container(raw, resolve=True))
    zone = (cfg.zone.center, cfg.zone.size) if a.zone else (None, None)
    axes, mask = reach(cfg, a.step)
    np.savez(a.out / "reach.npz", x=axes[0], y=axes[1], mask=mask)
    plot(cfg, axes, mask, zone, a.out / "reach_map.png")
    print(f"reachable {mask.mean():.2f} of {mask.size} table points; x {axes[0][mask.any(1)].round(2)}")
    for i, x in enumerate(axes[0]):
        ys = axes[1][mask[i]]
        print(f"x {x:+.2f}: y {ys.min():+.2f} .. {ys.max():+.2f} ({mask[i].sum()} pts)" if len(ys) else f"x {x:+.2f}: -")


if __name__ == "__main__":
    main()
