"""Clamp feasibility (privileged, scripted, CPU MuJoCo): can the explorer's tilted thumb-index/middle pinch clamp an
object (`envs/clamp.py`, strict and relaxed levels), lift it and hold it 2 s through the shake?

Not part of the training pipeline: it says whether the target behaviour exists in our simulation. Each trial is
`grasp_check.LiftTrial` with the explorer's pinch (pre-pinch `grasp_pre` x `close`, palm tilted by `grasp_tilt`,
shifted by `grasp_shift`): approach, close, lift to `explorer.pull_z`, hold `hold_time` s while force pulses of
`shake.scale` x the object's weight hit it every `shake.period` s. With coupling the commanded postures pass through
the claw coupling (`control/coupling.py`: the four fingers alike, abduction 0, pinky CMC `hand.pinky_cmc`).
(The top-down claw of v9 was measured here too and almost never clamps: v10 dropped it.)
    python -m tacfind.diagnostics.claw_check rubiks_cube tuna_fish_can dice large_marker mug banana bleach_cleanser
"""

import sys

import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf

from tacfind.control.coupling import couple
from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.grasp_check import LiftTrial
from tacfind.envs.objects import build_library
from tacfind.envs.scene import HAND

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def tip_state(trial: LiftTrial) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per finger (5), contacts of its distal segment (pad or hull) with the object: normal force (N), force on the
    pad alone (N), force-weighted outward object normal (unit, base)."""
    m, d = trial.m, trial.d
    tips = [m.body(f"{HAND}right_{f}_DP").id for f in FINGERS]
    pads = [m.geom(f"{HAND}right_{f}_elastomer").id for f in FINGERS]
    force, pad, normal, f6 = np.zeros(5), np.zeros(5), np.zeros((5, 3)), np.zeros(6)
    for c in range(d.ncon):
        g = d.contact.geom[c]
        if trial.obj_body not in m.geom_bodyid[g]:
            continue
        for i, b in enumerate(tips):
            for side in (0, 1):
                if m.geom_bodyid[g[side]] == b:
                    mujoco.mj_contactForce(m, d, c, f6)
                    force[i] += f6[0]
                    pad[i] += f6[0] * (g[side] == pads[i])
                    normal[i] += f6[0] * d.contact.frame[c][:3] * (1.0 if side == 1 else -1.0)  # object -> finger
    norm = np.linalg.norm(normal, axis=1, keepdims=True)
    return force, pad, np.where(norm > 0, normal / np.maximum(norm, 1e-9), 0.0)


def clamps(force: np.ndarray, pad: np.ndarray, normal: np.ndarray) -> tuple[bool, bool]:
    """(strict, relaxed): thumb pad + another pad >= 120 deg apart (normals of the whole distal segment stand in for
    the pad's own) | thumb + another finger's distal segment, one on its pad, >= 100 deg apart."""
    apart = lambda i, a: normal[0] @ normal[i] <= np.cos(np.radians(a))  # noqa: E731
    strict = pad[0] > 0 and any(pad[i] > 0 and apart(i, 120) for i in range(1, 5))
    relaxed = force[0] > 0 and any(force[i] > 0 and (pad[0] > 0 or pad[i] > 0) and apart(i, 100) for i in range(1, 5))
    return strict, relaxed


def trial(cfg, obj, rng, coupled: bool) -> dict:
    """One scripted pinch with the shake: success, highest lift (cm), strict / relaxed clamp share of the hold, peak
    thumb and finger forces (N)."""
    t, ex = LiftTrial(cfg, obj), cfg.explorer
    close = np.asarray(ex.close)
    if coupled:
        pinned = [0.0, 0.0, 0.0, cfg.hand.pinky_cmc, 0.0]
        close = couple(torch.tensor(np.r_[np.zeros(6), close], dtype=torch.float64)[None], pinned)[0, 6:].numpy()
    period, weight = round(cfg.collect.shake.period / t.dt), obj.mass * 9.81
    st = {"k": 0, "strict": [], "relaxed": [], "thumb": 0.0, "finger": 0.0}

    def on_step(phase: int) -> None:
        t.d.xfrc_applied[t.obj_body] = 0.0
        if phase != 4:  # 4 = the hold
            return
        force, pad, normal = tip_state(t)
        s, r = clamps(force, pad, normal)
        st["strict"].append(s), st["relaxed"].append(r)
        st["thumb"], st["finger"] = max(st["thumb"], force[0]), max(st["finger"], force[1:].max())
        if st["k"] % period == 0:
            u = rng.normal(size=3)
            t.d.xfrc_applied[t.obj_body, :3] = u / np.linalg.norm(u) * weight * rng.uniform(*cfg.collect.shake.scale)
        st["k"] += 1

    res = t.run(rng, ex.grasp_pre * close, close, ex.grasp_tilt, ex.grasp_shift, on_step=on_step)
    share = lambda k: float(np.mean(st[k])) if st[k] else 0.0  # noqa: E731
    return {"success": res["success"], "lift_cm": 100 * res["max_height"], "strict": share("strict"),
            "relaxed": share("relaxed"), "thumb_n": st["thumb"], "finger_n": st["finger"]}


def main(names: list[str], trials: int = 5, seed: int = 0, coupled: bool = True) -> None:
    cfg = plain(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml"))
    cfg.randomize.enabled, cfg.hold_time = False, 2.0
    rng, lib = np.random.default_rng(seed), {o.family: o for o in build_library(cfg.objects)}
    print(f"coupling {'on' if coupled else 'off'}; {trials} trials per object; shake {cfg.collect.shake.scale} x weight")
    print("object            mass g  size cm   held 2 s  lift cm max  strict share     relaxed share    thumb N finger N")
    for name in names:
        obj = lib[name]
        runs = [trial(cfg, obj, rng, coupled) for _ in range(trials)]
        size = "x".join(f"{v:.0f}" for v in sorted(100 * np.ptp(obj.cloud[:, :3], 0)))
        print(f"{name:17s} {1000 * obj.mass:6.0f}  {size:9s} {sum(r['success'] for r in runs)}/{trials}       "
              f"{max(r['lift_cm'] for r in runs):5.1f}     {' '.join(f'{r['strict']:.2f}' for r in runs)}  "
              f"{' '.join(f'{r['relaxed']:.2f}' for r in runs)}  {max(r['thumb_n'] for r in runs):6.1f} "
              f"{max(r['finger_n'] for r in runs):7.1f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["rubiks_cube", "tuna_fish_can"])
