"""Tactile diagnostic, simulation side: scripted single-object scenarios, per-step record of the fingertip sensing.

Not part of the training pipeline. Each scenario is a `grasp_check.LiftTrial` (CPU MuJoCo, one object on the table).
After every control step `Recorder` stores two things per pad (thumb..pinky):
- the raw simulator contacts that pass the env's pad filter (`Tactile.select`), in the pad frame: diagnostic only, the
  policy never sees them;
- the per-pad reading the policy receives (`Tactile.read`, no sensor noise): contact flag, wrench, force-weighted
  contact point and object surface normal.
Figures and videos: `tactile_viz.py`.
"""

import mujoco
import numpy as np
import torch

from tacfind.envs import ycb
from tacfind.envs.bin_env import REPO
from tacfind.envs.grasp_check import LiftTrial
from tacfind.envs.ik import palm_frame
from tacfind.envs.lift_variants import variant_args
from tacfind.envs.objects import catalogue_object
from tacfind.envs.scene import FINGERS, HAND
from tacfind.envs.sim import CpuSim
from tacfind.envs.tactile import Tactile

LIFT_PHASES = ("approach", "approach", "close", "lift", "hold")  # LiftTrial plan: above, descend, close, lift, hold
BUMP_PHASES = ("approach", "approach", "push", "rest")


class OneWorld:
    """One CPU `MjData` seen through the batched backend interface that `Tactile` reads (nworld = 1)."""

    contacts = CpuSim.contacts

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData):
        self.model, self.datas, self.nworld = m, [d], 1

    def __getattr__(self, name: str) -> torch.Tensor:  # xpos, xmat, geom_xpos: (1, n, ...) float32
        v = getattr(self.datas[0], name)
        return torch.as_tensor(v.reshape(len(v), 3, 3) if name.endswith("xmat") else v, dtype=torch.float32)[None]


def pad_frames(m: mujoco.MjModel) -> list[dict]:
    """Pad geometry per finger, in its distal-phalanx (tip) frame: "centre" (3,) m, "axes" (3, 3) rows u (longest
    extent), v, n (outward pad normal), "size_mm" (3,) extents along u, v, n, "outline" (V, 2) pad vertices in
    (u, v) mm relative to the centre (for drawing the pad shape)."""
    out = []
    for f in FINGERS:
        g, hull = m.geom(f"{HAND}right_{f}_elastomer"), m.geom(f"{HAND}right_{f}_DP")
        verts = []
        for geom in (g, hull):
            mesh, rot = geom.dataid[0], np.zeros(9)
            mujoco.mju_quat2Mat(rot, geom.quat)
            verts.append(m.mesh_vert[m.mesh_vertadr[mesh]:][:m.mesh_vertnum[mesh]] @ rot.reshape(3, 3).T + geom.pos)
        v, centre = verts[0], verts[0].mean(0)
        axes = np.linalg.svd(v - centre, full_matrices=False)[2]
        if axes[2] @ (centre - verts[1].mean(0)) < 0:  # the pad normal points away from the phalanx
            axes[2] *= -1
        axes[1] = np.cross(axes[2], axes[0])
        local = (v - g.pos) @ axes.T * 1000
        out.append({"centre": np.asarray(g.pos), "axes": axes, "size_mm": np.ptp(local, 0), "outline": local[:, :2]})
    return out


class Recorder:
    """Per-step record of one trial (call it after every control step with the phase index).

    Args:
        trial: the scenario's `LiftTrial` (its model and data are read, never changed).
        cfg: `env` config (force threshold and pad filter as in the env).
        phases: name of each plan phase.
    """

    def __init__(self, trial: LiftTrial, cfg, phases: tuple[str, ...]):
        self.trial, self.phases, self.world = trial, phases, OneWorld(trial.m, trial.d)
        self.tactile = Tactile(trial.m, cfg.force_threshold, torch.device("cpu"), cfg.pad_only, cfg.pad_margin)
        self.pads, self.top, self.steps = pad_frames(trial.m), cfg.table.top_z, []
        m = trial.m
        self.hand_geom = torch.tensor([m.body(m.geom_bodyid[g]).name.startswith(HAND) for g in range(m.ngeom)])
        self.obj_geom = torch.tensor([m.geom_bodyid[g] == trial.obj_body for g in range(m.ngeom)])
        self.slot = torch.zeros(1, 1, dtype=torch.long)

    def __call__(self, phase: int) -> None:
        w, axes = self.world, np.stack([p["axes"] for p in self.pads])  # (5, 3, 3)
        c, r = w.contacts(), self.tactile.read(w, self.slot, 1)
        sel, pad_first, pad, _, _ = self.tactile.select(w, c, self.slot)
        g = c["geom"]
        hand, obj = self.hand_geom[g], self.obj_geom[g]  # (C, 2)
        hand_obj = (hand[:, 0] & obj[:, 1]) | (hand[:, 1] & obj[:, 0])
        body = self.tactile.tip_body[pad]
        rel = c["pos"] - w.geom_xpos[0, self.tactile.pad_geom[pad]]
        local = torch.einsum("cji,cj->ci", w.xmat[0, body], rel).numpy()  # tip frame, relative to the pad centre
        pad, keep = pad.numpy(), sel.numpy()
        uvn = np.einsum("cij,cj->ci", axes[pad], local) * 1000  # mm
        on_elastomer = (torch.where(pad_first, g[:, 0], g[:, 1]) == self.tactile.pad_geom[pad]).numpy()
        proj = lambda v: np.einsum("kij,kj->ki", axes, v[0].numpy())  # (5, 3) tip frame -> pad (u, v, n)  # noqa: E731
        self.steps.append({
            "phase": self.phases[phase], "qpos": self.trial.d.qpos.copy(),
            "tcp": self.trial.d.site_xpos[self.trial.tcp].copy(),
            "height": self.trial.lowest() - self.top,
            "raw": [{"uvn": uvn[keep & (pad == k)], "fn": c["force"][:, 0].numpy()[keep & (pad == k)],
                     "elastomer": on_elastomer[keep & (pad == k)]} for k in range(len(FINGERS))],
            "hand_obj": int(hand_obj.sum()), "kept": int(sel.sum()),
            "valid": r["valid"][0].numpy(), "force": r["force"][0].numpy(),
            "point": proj(r["point_tip"]) * 1000, "f_pad": proj(r["wrench_tip"][..., :3]),
            "n_pad": proj(r["normal_tip"]),
            "point_base": r["point_base"][0].numpy(), "f_base": r["wrench_base"][0, :, :3].numpy(),
        })


def lift_scenario(cfg, lv, lift: dict, name: str) -> tuple[Recorder, dict]:
    """Scripted approach-close-lift of `name` with its best variant of the lift table `lift`, repeating the table's
    trials (same seeds) until one succeeds. Returns the recorder of that trial and {variant, trial, success}."""
    obj = catalogue_object(cfg.objects, name, REPO / cfg.assets)
    trial, vname = LiftTrial(cfg, obj), lift["objects"][name]["best"]
    rng = np.random.default_rng([lv.seed, list(ycb.CATALOGUE).index(name), list(lv.variants).index(vname)])
    for k in range(lv.trials):
        rec = Recorder(trial, cfg, LIFT_PHASES)
        res = trial.run(rng, **variant_args(cfg, lv, lv.variants[vname]), on_step=rec)
        if res["success"]:
            break
    return rec, {"variant": vname, "trial": k, "success": bool(res["success"])}


def bump_scenario(cfg, b) -> tuple[Recorder, dict]:
    """The open hand (home orientation) sweeps its back into the resting object `b.object` along the palm normal:
    the back of the hand and fingers sense nothing in the simulation. Returns the recorder and {object}."""
    obj = catalogue_object(cfg.objects, b.object, REPO / cfg.assets)
    trial, pre = LiftTrial(cfg, obj), np.asarray(cfg.explorer.open, float)
    rot = trial.setup(np.random.default_rng(b.seed), pre)
    _, verts = trial.hand_points(pre)
    verts = verts @ rot.T  # tcp frame -> base offsets
    normal = palm_frame(rot)[:, 0]  # the palm faces +normal, the back of the hand -normal
    back = -(verts @ normal).min()
    centre = trial.d.xpos[trial.obj_body].copy()
    radius = np.linalg.norm(obj.cloud[:, :2] - obj.cloud[:, :2].mean(0), axis=1).max()
    z = cfg.table.top_z + b.height - verts[:, 2].min()
    at = lambda s: np.array([*(centre[:2] + normal[:2] * (radius + back + s)), z])  # noqa: E731
    start = at(b.gap)
    plan = [(1.5, start + [0, 0, cfg.explorer.hover_z - z], pre), (1.5, start, pre), (2.5, at(-b.push), pre),
            (1.0, at(-b.push), pre)]
    rec = Recorder(trial, cfg, BUMP_PHASES)
    trial.follow(plan, rot, rec)
    return rec, {"object": b.object}


def summarize(rec: Recorder, stable) -> dict:
    """Numbers of one scenario: per pad (thumb..pinky) raw contacts min / median / max during the hold (lift) or the
    push (bump), peak |force| N, fraction of those steps with a valid reading, and the stability of the reported
    contact point (std in the pad plane, mm) and normal (median step-to-step change, deg)."""
    win = [s for s in rec.steps if s["phase"] in ("hold", "push")]
    out = {"steps": len(rec.steps), "window": win[0]["phase"], "window_steps": len(win),
           "hand_object_contacts_max": max(s["hand_obj"] for s in rec.steps),
           "pad_filter_kept_max": max(s["kept"] for s in rec.steps), "pads": {}}
    for k, f in enumerate(FINGERS):
        n_raw = np.array([len(s["raw"][k]["fn"]) for s in win])
        ok = [s for s in win if s["valid"][k]]
        pad = {"raw_contacts": {"min": int(n_raw.min()), "median": float(np.median(n_raw)), "max": int(n_raw.max())},
               "peak_force_n": round(float(max(s["force"][k] for s in rec.steps)), 3),
               "valid_frac": round(len(ok) / max(len(win), 1), 3)}
        if len(ok) >= 3:
            pts = np.array([s["point"][k][:2] for s in ok])
            nrm = np.array([s["n_pad"][k] for s in ok])
            step = np.degrees(np.arccos(np.clip((nrm[1:] * nrm[:-1]).sum(1), -1, 1)))
            pad |= {"point_std_mm": round(float(pts.std(0).max()), 3), "normal_step_deg_median": round(float(
                np.median(step)), 2), "normal_step_deg_max": round(float(step.max()), 2)}
            pad["stability"] = ("stable" if pad["point_std_mm"] <= stable.point_std_mm
                                and pad["normal_step_deg_median"] <= stable.normal_step_deg else "jittery")
        else:
            pad["stability"] = "no contact"
        out["pads"][f] = pad
    return out
