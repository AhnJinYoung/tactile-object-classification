"""Claw-clamp feasibility (privileged, scripted, CPU MuJoCo): can the claw posture clamp an object between the thumb
pad and the finger pads (`envs/clamp.py` definition), lift it 10 cm and hold it 2 s through the shake?

Not part of the training pipeline: it says whether the v10 target behaviour exists in our simulation. Each trial uses
`grasp_check.LiftTrial` (object alone at the zone centre, random orientation in half the trials, hand yawed so it
closes across the object's narrowest extent): the wide claw (`start.claw.wide`) comes down with the midpoint between
the thumb pad and the index / middle pads at the object's centre (no lower than lets the hand clear the table), closes
along `PATH` to a 4.5 cm pad gap (the hand squeezes whatever is wider; the four fingers stay coupled), lifts to `explorer.pull_z` and holds `hold_time` s while
force pulses of `shake.scale` x the object's weight hit it every `shake.period` s.
    python -m tacfind.diagnostics.claw_check rubiks_cube tuna_fish_can dice large_marker mug banana bleach_cleanser
"""

import sys

import mujoco
import numpy as np
from omegaconf import OmegaConf

from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.grasp_check import LiftTrial
from tacfind.envs.objects import build_library
from tacfind.envs.scene import HAND

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# closing path from the wide claw (12 cm): postures at pad gaps 10, 8, 6 and 4.5 cm whose thumb pad and finger-pad
# centroid stay within 2.6 cm of the wide claw's closing axis (found by search), so the pads squeeze along that axis
# instead of sweeping the object sideways (a straight joint-space line from wide to narrow swings the thumb across)
PATH = [[-0.097, 0.349, -0.341, 0.349, 0.511] + [0.696, 0.0, 0.398, 1.2] * 3 + [0.0, 0.696, 0.0, 0.398, 1.2],
        [-0.13, 0.295, -0.183, 0.349, 0.785] + [0.441, 0.0, 0.885, 1.396] * 3 + [0.0, 0.441, 0.0, 0.885, 1.396],
        [-0.171, 0.22, 0.093, 0.349, 1.058] + [0.264, 0.0, 1.307, 1.396] * 3 + [0.0, 0.264, 0.0, 1.307, 1.396],
        [-0.074, 0.222, 0.24, 0.323, 1.013] + [0.114, 0.0, 1.686, 1.396] * 3 + [0.0, 0.114, 0.0, 1.686, 1.396]]


def pad_state(trial: LiftTrial) -> tuple[np.ndarray, np.ndarray]:
    """Per pad (5): normal force on the object (N) and the force-weighted outward object normal (unit, base)."""
    m, d = trial.m, trial.d
    pads = [m.geom(f"{HAND}right_{f}_elastomer").id for f in FINGERS]
    force, normal, f6 = np.zeros(5), np.zeros((5, 3)), np.zeros(6)
    for c in range(d.ncon):
        g0, g1 = d.contact.geom[c]
        for i, pad in enumerate(pads):
            if pad in (g0, g1) and trial.obj_body in (m.geom_bodyid[g0], m.geom_bodyid[g1]):
                mujoco.mj_contactForce(m, d, c, f6)
                n = d.contact.frame[c][:3] * (1.0 if g1 == pad else -1.0)  # from the object towards the pad
                force[i] += f6[0]
                normal[i] += f6[0] * n
    norm = np.linalg.norm(normal, axis=1, keepdims=True)
    return force, np.where(norm > 0, normal / np.maximum(norm, 1e-9), 0.0)


def clamped(force: np.ndarray, normal: np.ndarray, angle: float = 120.0) -> bool:
    """Thumb pad and another pad on the object with normals at least `angle` deg apart (clamp.py, pads only)."""
    return force[0] > 0 and any(force[i] > 0 and normal[0] @ normal[i] <= np.cos(np.radians(angle))
                                for i in range(1, 5))


def trial(cfg, obj, rng, strategy: str = "path") -> dict:
    """One scripted claw grasp with the shake; `strategy`: path (`PATH`) | line (straight joint-space line from the
    wide claw to 1.5 x (narrow - wide)) | pinch (the explorer's tilted pinch, `grasp_check`). Returns clamp share during the hold, peak pad forces, success."""
    t = LiftTrial(cfg, obj)
    wide, narrow = np.array(cfg.start.claw.wide), np.array(cfg.start.claw.narrow)
    lo, hi = t.m.actuator_ctrlrange[6:].T
    path = [np.clip(q, lo, hi) for q in PATH] if strategy == "path" else [np.clip(wide + 1.5 * (narrow - wide), lo, hi)]
    weight = obj.mass * 9.81
    period = round(cfg.collect.shake.period / t.dt)
    st = {"k": 0, "clamp": [], "thumb": 0.0, "finger": 0.0}

    def on_step(phase: int) -> None:
        t.d.xfrc_applied[t.obj_body] = 0.0
        if phase == 4:  # the hold: clamp, forces and the shake pulse for the next control step
            force, normal = pad_state(t)
            st["clamp"].append(clamped(force, normal))
            st["thumb"], st["finger"] = max(st["thumb"], force[0]), max(st["finger"], force[1:].max())
            if st["k"] % period == 0:
                u = rng.normal(size=3)
                t.d.xfrc_applied[t.obj_body, :3] = u / np.linalg.norm(u) * weight * rng.uniform(*cfg.collect.shake.scale)
            st["k"] += 1

    top, ex = cfg.table.top_z, cfg.explorer
    if strategy == "pinch":  # the explorer's tilted thumb-index/middle pinch (grasp_check: lifts 51 / 63 objects)
        close = np.asarray(ex.close)
        res = t.run(rng, ex.grasp_pre * close, close, ex.grasp_tilt, ex.grasp_shift, on_step=on_step)
        return {"success": res["success"], "lift_cm": 100 * res["max_height"], "thumb_n": st["thumb"],
                "clamp": float(np.mean(st["clamp"])) if st["clamp"] else 0.0, "finger_n": st["finger"]}
    rot = t.setup(rng, wide)
    yaw = t.align_yaw(wide, rot)
    rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]) @ rot
    mid, verts = t.hand_points(wide)  # pad midpoint and hand vertices, tcp frame
    low = t.d.xpos[t.obj_body] - rot @ mid
    low[2] = max(low[2], top + 0.008 - (verts @ rot.T)[:, 2].min())
    above, high = low + [0, 0, ex.hover_z - low[2]], low + [0, 0, ex.pull_z - low[2]]
    best = [0.0, True]

    def track(phase: int) -> None:
        h = t.lowest() - top
        best[0], best[1] = max(best[0], h), best[1] and (phase < 4 or h >= cfg.lift_height)
        on_step(phase)

    n = len(path)  # follow's phases: 0 above, 1 down, 2..n+1 close, n+2 lift, n+3 hold -> track's 0-4
    stage = lambda ph: ph if ph < 2 else 2 if ph < n + 2 else ph - n + 1  # noqa: E731
    t.follow([(1.5, above, wide), (1.5, low, wide), *[(0.25, low, q) for q in path], (2.0, high, path[-1]),
              (cfg.hold_time, high, path[-1])], rot, lambda ph: track(stage(ph)))
    res = {"success": best[1], "max_height": best[0]}
    return {"success": res["success"], "lift_cm": 100 * res["max_height"],
            "clamp": float(np.mean(st["clamp"])) if st["clamp"] else 0.0, "thumb_n": st["thumb"],
            "finger_n": st["finger"]}


def main(names: list[str], trials: int = 5, seed: int = 0, strategies=("path", "line", "pinch")) -> None:
    cfg = plain(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml"))
    cfg.randomize.enabled, cfg.hold_time = False, 2.0
    cfg.collect.shake.scale = [0.5, 1.5]
    rng = np.random.default_rng(seed)
    lib = {o.family: o for o in build_library(cfg.objects)}
    print("object            close  mass g  size cm  success  lift cm (max)  clamp share of hold  thumb N  finger N")
    for name, strategy in [(n, s) for n in names for s in strategies]:
        obj = lib[name]
        runs = [trial(cfg, obj, rng, strategy) for _ in range(trials)]
        size = 100 * np.ptp(obj.cloud[:, :3], 0)
        print(f"{name:17s} {strategy:5s} {1000 * obj.mass:6.0f}  {'x'.join(f'{s:.0f}' for s in sorted(size))!s:8s} "
              f"{sum(r['success'] for r in runs)}/{trials}      "
              f"{max(r['lift_cm'] for r in runs):5.1f}          "
              f"{', '.join(f'{r['clamp']:.2f}' for r in runs):18s}  "
              f"{max(r['thumb_n'] for r in runs):6.1f}  {max(r['finger_n'] for r in runs):7.1f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["rubiks_cube", "tuna_fish_can"])
