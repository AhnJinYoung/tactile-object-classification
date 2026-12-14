"""Squeeze test of the softness map (`tacfind/envs/softness.py`): a fingertip-sized indenter pressed into a test block
of a given target stiffness K5 resting on a rigid table; the measured force-indentation slope K5_sim is compared with
the target. Checks the map over block masses, CPU MuJoCo
against MuJoCo Warp, and stability at the training timestep.

Indenters: `sphere` (12 mm diameter) and `tip` (the Sharpa index distal phalanx: phalanx hull + elastomer pad meshes,
pad facing down). Each rides a vertical slide joint with the fingertip's inverse weight (`IW_PAD`) and is pushed by a
motor: `f_touch` until it rests on the block (height z0), then a 1 s ramp to `f_press` held 2 s (height z1);
K5_sim = (f_press - f_touch) / (z0 - z1). The map's `load_share` (contacts sharing the load, table contacts in series)
is what this test calibrates. The block's pieces are mesh boxes with the GSO priority and the map's
solref / solimp; the table keeps the rigid preset.

    python -m tacfind.diagnostics.squeeze <out dir> [--warp] [--force F] [--kinds ...] [--k5 ...] [--masses ...]
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from tacfind.envs.scene import GSO_PRIORITY, HAND_XML
from tacfind.envs.softness import IW_PAD, contact_params, rigid_stiffness

REPO = Path(__file__).resolve().parents[2]
TIMESTEP, TC_RIGID, BLOCK = 0.002, 0.004, (0.04, 0.04, 0.06)   # s, s, half sizes m
K5S = (0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, float("inf"))      # N/mm; inf = the rigid preset
MASSES = (0.005, 0.05, 0.5, 2.3)                                 # kg


def tip_geoms() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """[(vertices (n, 3) in the indenter frame, geom name)] of the index distal phalanx's colliding geoms, rotated
    so the pad faces -z."""
    m = mujoco.MjModel.from_xml_path(str(REPO / "third_party" / HAND_XML))
    body = m.body("right_index_DP").id
    out = []
    for g in np.nonzero(m.geom_bodyid == body)[0]:
        if m.geom_contype[g]:
            d = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[d]:m.mesh_vertadr[d] + m.mesh_vertnum[d]]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, m.geom_quat[g])
            out.append((v @ rot.reshape(3, 3).T + m.geom_pos[g], m.geom(g).name))
    pad = next(v for v, n in out if "elastomer" in n).mean(0) - next(v for v, n in out if "elastomer" not in n).mean(0)
    a = pad / np.linalg.norm(pad)  # pad outward direction -> -z
    q = np.zeros(4)
    mujoco.mju_quatZ2Vec(q, -a)  # takes +z to -a
    qi = np.array([q[0], -q[1], -q[2], -q[3]])  # the inverse takes -a to +z, so the pad (+a) to -z
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, qi)
    return [(v @ rot.reshape(3, 3).T, n) for v, n in out]


def build(kind: str, mass: float, k5: float) -> tuple[mujoco.MjModel, float]:
    """Table + block (mass kg, target K5 N/mm) + indenter on a slide; returns the model and the indenter start z."""
    spec = mujoco.MjSpec()
    spec.option.timestep, spec.option.cone, spec.option.impratio = TIMESTEP, mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    rigid = dict(solref=[TC_RIGID, 1.0], solimp=[0.9, 0.95, 0.001, 0.5, 2.0])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.3, 0.3, 0.02], pos=[0, 0, -0.02], **rigid,
                            friction=[0.4, 0.005, 0.0001])
    sx, sy, sz = BLOCK
    corners = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
    spec.add_mesh(name="block", uservert=corners.ravel().tolist())
    ref, imp, _ = contact_params(torch.tensor([k5], dtype=torch.float64), torch.tensor([1.0 / mass],
                                 dtype=torch.float64), TC_RIGID)
    blk = spec.worldbody.add_body(name="block", pos=[0, 0, sz])
    blk.add_freejoint()
    blk.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="block", mass=mass, priority=GSO_PRIORITY, condim=6,
                 friction=[0.6, 0.01, 0.002], solref=ref[0].tolist(), solimp=imp[0].tolist())
    ind = spec.worldbody.add_body(name="indenter", pos=[0, 0, 0], gravcomp=1.0)
    ind.add_joint(name="slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=2.0)
    pad = dict(priority=2, condim=3, friction=[1.0, 0.005, 0.0001], **rigid)
    if kind == "sphere":
        ind.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.006, 0, 0], **pad)
        low = -0.006
    else:
        geoms = tip_geoms()
        for i, (v, _) in enumerate(geoms):
            spec.add_mesh(name=f"tip{i}", uservert=v.ravel().tolist())
            ind.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"tip{i}", **pad)
        low = min(v[:, 2].min() for v, _ in geoms)
    # the slide body's inverse weight is 1 / m: pick m so it equals the fingertip's
    ind.mass, ind.inertia, ind.explicitinertial = 1.0 / IW_PAD, [1e-5] * 3, True
    act = spec.add_actuator(name="press", target="slide", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.gainprm[0], act.ctrlrange, act.ctrllimited = 1.0, [-100, 100], mujoco.mjtLimited.mjLIMITED_TRUE
    m = spec.compile()
    return m, 2 * sz - low + 0.002


def press(m: mujoco.MjModel, z_start: float, f_touch: float, f_press: float, warp: bool = False) -> dict:
    """Push the indenter (see the module docstring); returns heights, K5_sim (N/mm), depth and stability numbers."""
    d = mujoco.MjData(m)
    d.qpos[m.jnt_qposadr[m.joint("slide").id]] = z_start
    mujoco.mj_forward(m, d)
    stepper = WarpStepper(m, d) if warp else None
    n = lambda s: int(round(s / TIMESTEP))  # noqa: E731
    sched = np.concatenate([np.full(n(1.0), f_touch), np.linspace(f_touch, f_press, n(1.0)), np.full(n(2.0), f_press)])
    z = np.zeros(len(sched))
    qz = m.jnt_qposadr[m.joint("slide").id]
    for i, f in enumerate(sched):
        if stepper:
            z[i] = stepper.step(-f)[qz]
        else:
            d.ctrl[0] = -f
            mujoco.mj_step(m, d)
            z[i] = d.qpos[qz]
    if stepper:
        stepper.pull(d)
        mujoco.mj_forward(m, d)
    z0, z1 = z[n(0.9):n(1.0)].mean(), z[-n(0.2):].mean()
    ind, blk = m.body("indenter").id, m.body("block").id
    pen = [-d.contact.dist[c] for c in range(d.ncon) if {m.geom_bodyid[g] for g in d.contact.geom[c]} == {ind, blk}]
    return {"z0": z0, "z1": z1, "k5_sim": (f_press - f_touch) / max(z0 - z1, 1e-9) / 1e3,
            "depth_mm": 1e3 * max(pen, default=0.0), "n_contacts": len(pen), "jitter_um": 1e6 * z[-n(0.3):].std(),
            "finite": bool(np.isfinite(z).all())}


class WarpStepper:
    """One world of the model in MuJoCo Warp (device from warp's default), stepped one timestep at a time."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData):
        import mujoco_warp as mjw
        import warp as wp
        self.mjw, self.wp = mjw, wp
        self.m, self.d = mjw.put_model(m), mjw.put_data(m, d, nconmax=64, njmax=256)

    def step(self, ctrl: float) -> np.ndarray:
        self.wp.copy(self.d.ctrl, self.wp.array(np.array([[ctrl]], np.float32), dtype=float))
        self.mjw.step(self.m, self.d)
        return self.d.qpos.numpy()[0]

    def pull(self, d: mujoco.MjData) -> None:
        d.qpos[:], d.qvel[:] = self.d.qpos.numpy()[0], self.d.qvel.numpy()[0]


def sweep(kinds, k5s, masses, f_touch: float, f_press: float, warp: bool) -> list[dict]:
    """Every indenter x target K5 x block mass; rows with the target, K5_sim and the rigid preset's slope."""
    rows = []
    for kind in kinds:
        for mass in masses:
            for k5 in k5s:
                m, z = build(kind, mass, k5)
                r = press(m, z, f_touch, f_press, warp)
                ceil = float(rigid_stiffness(torch.tensor(1.0 / mass + IW_PAD), TC_RIGID)) / 1e3
                rows.append({"indenter": kind, "mass": mass, "k5": k5,
                             "rigid_ceiling_k5": ceil, "backend": "warp" if warp else "cpu", **r})
                print(json.dumps(rows[-1]), flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--warp", action="store_true")
    p.add_argument("--force", type=float, default=5.0)
    p.add_argument("--kinds", nargs="+", default=["sphere", "tip"])
    p.add_argument("--k5", type=float, nargs="+", default=K5S)
    p.add_argument("--masses", type=float, nargs="+", default=MASSES)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = sweep(a.kinds, a.k5, a.masses, 0.05, a.force, a.warp)
    (a.out / f"squeeze_{'warp' if a.warp else 'cpu'}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
