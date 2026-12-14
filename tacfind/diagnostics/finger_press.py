"""Finger press of the softness experiment: the real Sharpa hand (MJCF position servos, the official gains, the
hard torque caps of the softness runs) closes its index finger slowly onto a block of a given contact stiffness K5
resting on a rigid table, then holds. Measures what proprioception can feel: the summed flexion torque of the index
joints against their summed travel after contact (the slope, N m / rad, low on soft blocks, high on rigid ones), the
pad force reached under the cap (the fingertip force ceiling) and the penetration.

The hand is fixed in space and oriented so that the pad moves straight down at mid-close; only the index distal
phalanx collides (the other digits stay open and out of the way). The close ramps the index MCP / PIP / DIP targets
from open to `--close` of their ranges over `--ramp` s at the env's 20 Hz control rate, then holds 1 s.

    python -m tacfind.diagnostics.finger_press <out.json> [--k5 ...] [--mass M] [--ramp S] [--cap C] [--force-cap C]
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from tacfind.envs.scene import GSO_PRIORITY, hand_spec
from tacfind.envs.softness import contact_params
from tacfind.proc import set_title

REPO = Path(__file__).resolve().parents[2]
TIMESTEP, SUBSTEPS, TC_RIGID = 0.002, 25, 0.004
JOINTS = ("right_index_MCP_FE", "right_index_PIP", "right_index_DIP")
K5S = (0.1, 0.3, 1.0, 3.0, 10.0, float("inf"))
RIGID = dict(solref=[TC_RIGID, 1.0], solimp=[0.9, 0.95, 0.001, 0.5, 2.0])


def hand(cap: float | None, force_cap: float | None) -> mujoco.MjSpec:
    """The Sharpa hand spec with the official gains and the given caps (`finger_torque_cap`, `hand_force_cap`)."""
    cfg = SimpleNamespace(finger_gains="mjcf", finger_torque_cap=cap, hand_force_cap=force_cap)
    h = hand_spec(cfg, REPO / "third_party")
    for g in h.geoms:  # only the index distal phalanx touches the block
        if g.contype and "index_DP" not in g.parent.name and "index_elastomer" not in g.name:
            g.contype = g.conaffinity = 0
    for b in h.bodies:
        b.gravcomp = 1.0
    return h


def pad_path(close: float) -> tuple[np.ndarray, np.ndarray]:
    """Index pad vertices (hand frame) at mid-close and the pad's direction of motion there (unit)."""
    m = hand(None, None).compile()
    d = mujoco.MjData(m)
    g = m.geom("right_index_elastomer").id
    v = m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]]

    def verts(s: float) -> np.ndarray:
        for j in JOINTS:
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = s * close * m.jnt_range[m.joint(j).id, 1]
        mujoco.mj_kinematics(m, d)
        return v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]

    move = verts(0.55).mean(0) - verts(0.45).mean(0)
    return verts(0.5), move / np.linalg.norm(move)


def build(k5: float, mass: float, cap, force_cap, close: float) -> mujoco.MjModel:
    """Table, block (half sizes 40 x 40 x 60 mm, `mass` kg, target K5 N/mm) and the hand above it."""
    spec = mujoco.MjSpec()
    spec.option.timestep, spec.option.cone, spec.option.impratio = TIMESTEP, mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.3, 0.3, 0.02], pos=[0, 0, -0.02], **RIGID)
    ref, imp, _ = contact_params(torch.tensor([k5], dtype=torch.float64), torch.tensor([1.0 / mass],
                                 dtype=torch.float64), TC_RIGID)
    corners = np.array([[x, y, z] for x in (-0.04, 0.04) for y in (-0.04, 0.04) for z in (-0.06, 0.06)])
    spec.add_mesh(name="block", uservert=corners.ravel().tolist())
    blk = spec.worldbody.add_body(name="block", pos=[0, 0, 0.06])
    blk.add_freejoint()
    blk.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="block", mass=mass, priority=GSO_PRIORITY, condim=6,
                 friction=[0.8, 0.01, 0.002], solref=ref[0].tolist(), solimp=imp[0].tolist())
    verts, move = pad_path(close)
    q = np.zeros(4)
    mujoco.mju_quatZ2Vec(q, -move)  # takes +z to -move; its inverse takes the motion to -z
    q = np.array([q[0], -q[1], -q[2], -q[3]])
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, q)
    low = verts @ rot.reshape(3, 3).T
    pos = np.array([0.0, 0.0, 0.12]) - np.array([*low.mean(0)[:2], low[:, 2].min()])  # pad touches at mid-close
    frame = spec.worldbody.add_frame(pos=pos.tolist(), quat=q.tolist())
    spec.attach(hand(cap, force_cap), frame=frame, prefix="hand/")
    return spec.compile()


def run(m: mujoco.MjModel, ramp: float, close: float) -> dict:
    """Close and hold; per control step the index torques (N m), angles (rad) and pad force (N)."""
    d = mujoco.MjData(m)
    act = [m.actuator(f"hand/{j}_ctrl").id for j in JOINTS]
    jnt = [m.joint(f"hand/{j}").id for j in JOINTS]
    top = [m.jnt_range[j, 1] * close for j in jnt]
    pad, blk = m.geom("hand/right_index_elastomer").id, m.body("block").id
    n_ramp, n_hold = int(round(ramp / (TIMESTEP * SUBSTEPS))), int(round(1.0 / (TIMESTEP * SUBSTEPS)))
    rows, f6 = [], np.zeros(6)
    for k in range(n_ramp + n_hold):
        d.ctrl[act] = np.array(top) * min(1.0, (k + 1) / n_ramp)
        mujoco.mj_step(m, d, nstep=SUBSTEPS)
        force, depth = 0.0, 0.0
        for c in range(d.ncon):
            g1, g2 = d.contact.geom[c]
            if pad in (g1, g2) and blk in (m.geom_bodyid[g1], m.geom_bodyid[g2]):
                mujoco.mj_contactForce(m, d, c, f6)
                force, depth = force + f6[0], max(depth, -d.contact.dist[c])
        rows.append([*d.actuator_force[act], *d.qpos[m.jnt_qposadr[jnt]], force, depth, d.geom_xpos[pad, 2]])
    return {"rows": np.asarray(rows), "limit": m.actuator_forcerange[act, 1].tolist(), "finite": bool(
        np.isfinite(d.qpos).all())}


def summarise(r: dict) -> dict:
    """The loading phase: from contact onset to the first joint reaching its cap (after which the finger buckles at
    the PIP and the signals stop following the object). Over it: the MCP torque-vs-angle slope (N m / rad), the
    pad's descent (mm) and the tip stiffness the hand feels, pad force rise / pad descent (N/mm: finger and object
    in series). Also the peak pad force and penetration of the whole press, and the share of steps at a cap."""
    x, lim = r["rows"], np.array(r["limit"])
    f = x[:, 6]
    sat = (np.abs(x[:, :3]) >= 0.98 * lim).any(1)
    on = np.flatnonzero(f > 0.05)
    out = {"finite": r["finite"], "peak_force_n": float(f.max()), "peak_depth_mm": 1e3 * float(x[:, 7].max()),
           "cap_nm": r["limit"], "at_cap_share": float(sat.mean())}
    if len(on) < 2:
        return out | {"onset_step": None}
    a = on[0]
    b = a + 1 + int(np.argmax(sat[a + 1:])) if sat[a + 1:].any() else len(x) - 1
    dq, dz = x[b, 3] - x[a, 3], 1e3 * (x[a, 8] - x[b, 8])
    return out | {"onset_step": int(a), "loading_steps": int(b - a), "force_at_cap_n": float(f[b]),
                  "mcp_slope_nm_per_rad": float((abs(x[b, 0]) - abs(x[a, 0])) / dq) if dq > 1e-4 else None,
                  "mcp_travel_rad": float(dq), "pad_descent_mm": float(dz),
                  "tip_stiffness_n_per_mm": float((f[b] - f[a]) / dz) if dz > 1e-3 else None}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--k5", type=float, nargs="+", default=K5S)
    p.add_argument("--mass", type=float, default=0.2)
    p.add_argument("--ramp", type=float, default=4.0)
    p.add_argument("--close", type=float, default=0.8)
    p.add_argument("--cap", type=float, default=0.7)
    p.add_argument("--force-cap", type=float, default=0.8)
    a = p.parse_args()
    set_title("finger_press")
    res = []
    for k5 in a.k5:
        r = run(build(k5, a.mass, a.cap, a.force_cap, a.close), a.ramp, a.close)
        res.append({"k5": k5, "mass": a.mass, "cap": a.cap, "force_cap": a.force_cap, **summarise(r),
                    "trace": r["rows"].round(5).tolist()})
        print(json.dumps({k: v for k, v in res[-1].items() if k != "trace"}), flush=True)
    a.out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
