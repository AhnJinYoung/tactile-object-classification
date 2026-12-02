"""Whole-hand grab feasibility (privileged, scripted, CPU MuJoCo): can the GRAB primitive (`control/grab.py`) pick each
training object off the table, lift it 20 cm and hold it 2 s through the shake?

Not part of the training pipeline. Per trial (`grasp_check.LiftTrial` scene: the object alone at the zone centre,
random orientation in half the trials): the open hand comes over the object in one of three approach poses, descends
until its grasp point (mean of the palm centre and the five pad centres at half grip) sits at the object's centre (no
lower than lets the open hand clear the table; the descent stops when the open hand touches the object with 2 N),
the grip closes in 1 s (compliant digits) and settles 0.5 s, the arm
lifts 20 cm in 2 s, then holds 2 s while force pulses of 0.5-1.5 x the object's weight hit it every 0.2 s.
    side      tool down (home), palm vertical: the fingers sweep around the object toward the thumb
    tilted    the explorer's pinch tilt (-1.2 rad): palm turned toward the table
    palm_down tilt -pi / 2: palm facing the table, the object under the palm
Yaw: the thumb-to-fingers axis across the object's narrowest horizontal extent, + uniform +-0.4 rad in 2 of 5 trials.
    python -m tacfind.diagnostics.grab_check [objects...]   # all 40 training objects by default
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf

from tacfind.control.grab import DIGITS, GrabHand
from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.grasp_check import LiftTrial
from tacfind.envs.ik import tilt_rotation
from tacfind.envs.objects import build_library, split_indices
from tacfind.envs.scene import HAND

VARIANTS = {"side": 0.0, "tilted": -1.2, "palm_down": -np.pi / 2}
NAMES = ("thumb", "index", "middle", "ring", "pinky")


def cfg_env():
    cfg = plain(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml"))
    cfg.randomize.enabled, cfg.hold_time = False, 2.0
    return cfg


class GrabTrial(LiftTrial):
    """A LiftTrial driven by the grab primitive instead of fixed hand postures."""

    def __init__(self, cfg, obj):
        super().__init__(cfg, obj)
        m = self.m
        self.grab = GrabHand(cfg.hand.grab, 1, "cpu")
        self.digit_of = {}  # hand geom -> digit (0 thumb .. 4 pinky); palm geoms -> 5
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if name.startswith(HAND) and m.geom_contype[g]:
                self.digit_of[g] = next((k for k, f in enumerate(NAMES) if f"_{f}_" in name), 5)
        self.pads = {m.geom(f"{HAND}right_{f}_elastomer").id: k for k, f in enumerate(NAMES)}

    def contacts(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Per part (5 digits + palm): object contact force (N); pad force per digit (N); deepest penetration (m)."""
        m, d, f6 = self.m, self.d, np.zeros(6)
        part, pad, deep = np.zeros(6), np.zeros(5), 0.0
        for c in range(d.ncon):
            g = d.contact.geom[c]
            if self.obj_body not in m.geom_bodyid[g]:
                continue
            hand = [x for x in g if x in self.digit_of]
            if not hand:
                continue
            mujoco.mj_contactForce(m, d, c, f6)
            part[self.digit_of[hand[0]]] += f6[0]
            if hand[0] in self.pads:
                pad[self.pads[hand[0]]] += f6[0]
            deep = max(deep, -float(d.contact.dist[c]))
        return part, pad, deep

    def grasp_point(self, tilt_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Grasp point (3,) and open-hand vertices (V, 3) in the tcp frame (posture-dependent, from LiftTrial)."""
        half, _ = self._points(self.grab.posture(torch.tensor([0.5]))[0].numpy())
        _, verts = self.hand_points(self.grab.open.numpy())
        return half, verts

    def _points(self, posture: np.ndarray) -> tuple[np.ndarray, None]:
        m, d = self.m, mujoco.MjData(self.m)
        d.qpos[self.arm_q], d.qpos[self.hand_q] = self.cfg.arm_home, posture
        mujoco.mj_kinematics(m, d)
        pts = [d.geom_xpos[g] for g in self.pads] + [d.geom_xpos[m.geom(f"{HAND}right_hand_C_MC").id]]
        p = np.mean([np.mean(pts[:5], 0), pts[5]], 0)
        return (p - d.site_xpos[self.tcp]) @ d.site_xmat[self.tcp].reshape(3, 3), None

    def run_grab(self, rng, tilt: float, yaw_noise: float, regrab: bool = False) -> dict:
        """One trial; `regrab`: grab, open again, rise 5 cm, come back down and grab a second time before lifting
        (the episode can continue after a failed grab: opening always works)."""
        cfg, d, top, ex = self.cfg, self.d, self.cfg.table.top_z, self.cfg.explorer
        open_q = self.grab.open.numpy()
        rot = self.setup(rng, open_q)
        rot = tilt_rotation(tilt, rot) @ rot
        yaw = self.align_yaw(open_q, rot) + yaw_noise
        rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]) @ rot
        point, verts = self.grasp_point(rot)
        low = d.xpos[self.obj_body] - rot @ point
        low[2] = max(low[2], top + 0.008 - (verts @ rot.T)[:, 2].min())
        above = low + [0, 0, ex.hover_z - low[2]]
        self.grab.reset(torch.tensor([True]))
        st = {"peak": np.zeros(6), "pad": np.zeros(5), "deep": 0.0, "held": True, "best": 0.0, "hold_part": np.zeros(6),
              "k": 0, "q": None, "low": low}
        period, weight = round(cfg.collect.shake.period / self.dt), self.obj.mass * 9.81
        tail = [("down", 1.5), ("grab", 1.5)] + [("open", 1.0), ("rise", 1.0), ("down", 1.0), ("grab", 1.5)] * regrab
        plan = [("move", 1.5)] + tail + [("lift", 2.0), ("hold", cfg.hold_time)]
        start = d.site_xpos[self.tcp].copy()
        for tag, duration in plan:
            goal = {"move": above, "lift": st["low"] + [0, 0, 0.2], "hold": st["low"] + [0, 0, 0.2],
                    "rise": st["low"] + [0, 0, 0.05]}.get(tag, st["low"])
            n, grip = round(duration / self.dt), 1.0 if tag in ("grab", "lift", "hold") else 0.0
            for k in range(1, n + 1):
                part, pad, deep = self.contacts()
                if tag == "down" and part.sum() > 2.0:  # descend until the open hand touches the object
                    st["low"] = goal = start = d.site_xpos[self.tcp].copy()
                d.ctrl[:6] = self._ik(start + min(1.0, k / n) * (goal - start), rot)
                cmd = torch.full((1, 22), 1.0 if grip else -1.0)
                q = torch.tensor(d.qpos[self.hand_q], dtype=torch.float32)[None]
                d.ctrl[6:] = self.grab(cmd, q, torch.tensor(part[:5], dtype=torch.float32)[None])[0].numpy()
                d.xfrc_applied[self.obj_body] = 0.0
                if tag == "hold":
                    if st["k"] % period == 0:
                        u = rng.normal(size=3)
                        d.xfrc_applied[self.obj_body, :3] = u / np.linalg.norm(u) * weight * rng.uniform(0.5, 1.5)
                    st["k"] += 1
                    st["hold_part"] += part > 0.5
                mujoco.mj_step(self.m, d, nstep=cfg.substeps)
                h = self.lowest() - top
                st["best"] = max(st["best"], h)
                if tag in ("grab", "lift", "hold"):
                    st["peak"], st["pad"] = np.maximum(st["peak"], part), np.maximum(st["pad"], pad)
                    st["deep"] = max(st["deep"], deep)
                if tag == "hold":
                    st["held"] &= h >= cfg.lift_height
                    if k == n // 2:
                        st["q"] = d.qpos.copy()
            start = goal
        held_by = [p for p, c in zip(NAMES + ("palm",), st["hold_part"]) if c > 0.5 * st["k"]]
        return {"held": bool(st["held"]), "lift_cm": 100 * st["best"], "peak_n": st["peak"].round(1).tolist(),
                "pad_n": st["pad"].round(1).tolist(), "deep_mm": 1000 * st["deep"], "by": held_by, "qpos": st["q"],
                "yaw": yaw, "rot": rot}


def run_object(args) -> dict:
    name, trials, seed = args
    torch.set_num_threads(1)
    cfg = cfg_env()
    obj = next(o for o in build_library(cfg.objects) if o.family == name)
    rng, out = np.random.default_rng(seed), {}
    for variant, tilt in VARIANTS.items():
        t = GrabTrial(cfg, obj)
        out[variant] = [t.run_grab(rng, tilt, rng.uniform(-0.4, 0.4) if i >= 3 else 0.0) for i in range(trials)]
    return {"name": name, "mass_g": 1000 * obj.mass, "size_cm": sorted((100 * np.ptp(obj.cloud[:, :3], 0)).tolist()),
            "trials": out}


def main(names: list[str], trials: int = 5, workers: int = 4, out: Path = REPO / "runs" / "dev" / "v11") -> None:
    cfg = cfg_env()
    lib = build_library(cfg.objects)
    names = names or [lib[i].family for i in split_indices(cfg.objects, "train")]
    with Pool(workers) as pool:
        results = pool.map(run_object, [(n, trials, i) for i, n in enumerate(names)])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        best = max(r["trials"], key=lambda v: sum(t["held"] for t in r["trials"][v]))
        ts = r["trials"][best]
        ok = [t for t in ts if t["held"]]
        rows.append({"object": r["name"], "mass_g": round(r["mass_g"]), "size_cm": [round(s, 1) for s in r["size_cm"]],
                     "held": {v: sum(t["held"] for t in r["trials"][v]) for v in VARIANTS}, "best": best,
                     "peak_digit_n": max((max(t["peak_n"]) for t in ts), default=0.0),
                     "deep_mm": round(max(t["deep_mm"] for t in ts), 1),
                     "held_by": ok[0]["by"] if ok else ts[0]["by"]})
    rows.sort(key=lambda x: (max(x["held"].values()), x["object"]))
    (out / "grab_feasibility.json").write_text(json.dumps(rows, indent=1))
    print("object             mass g  size cm         side tilted palm_down  best       peak N  deep mm  held by")
    for x in rows:
        h = x["held"]
        print(f"{x['object']:18s} {x['mass_g']:6d}  {'x'.join(f'{s:.0f}' for s in x['size_cm']):14s} "
              f"{h['side']}/{trials}  {h['tilted']}/{trials}    {h['palm_down']}/{trials}      {x['best']:10s} "
              f"{x['peak_digit_n']:6.1f}  {x['deep_mm']:6.1f}   {'+'.join(x['held_by'])}", flush=True)
    sheet(results, out / "grab_feasibility.png")


def sheet(results: list[dict], path: Path) -> None:
    """One tile per object (best variant, mid-hold state of a held trial, else the last): overview, side, front and a
    hand close-up, 2 x 2 at 150 x 112 px, objects on an 8-wide grid."""
    import imageio
    from PIL import Image, ImageDraw
    cfg = cfg_env()
    lib = {o.family: o for o in build_library(cfg.objects)}
    tiles = []
    for r in results:
        best = max(r["trials"], key=lambda v: sum(t["held"] for t in r["trials"][v]))
        ts = r["trials"][best]
        t = next((x for x in ts if x["held"]), ts[-1])
        trial = GrabTrial(cfg, lib[r["name"]])
        if t["qpos"] is not None:
            trial.d.qpos[:] = t["qpos"]
        mujoco.mj_forward(trial.m, trial.d)
        ren = mujoco.Renderer(trial.m, 112, 150)
        cam, views = mujoco.MjvCamera(), []
        for az, el, dist in ((30, -40, 0.9), (90, -10, 0.7), (180, -15, 0.7), (150, -30, 0.35)):
            cam.lookat[:] = trial.d.xpos[trial.obj_body]
            cam.azimuth, cam.elevation, cam.distance = az, el, dist
            ren.update_scene(trial.d, cam)
            views.append(ren.render())
        tile = np.concatenate([np.concatenate(views[:2], 1), np.concatenate(views[2:], 1)], 0)
        bar = Image.new("RGB", (tile.shape[1], 14), (0, 110, 0) if t["held"] else (150, 0, 0))  # green: held 2 s
        held = sum(x["held"] for x in ts)
        ImageDraw.Draw(bar).text((3, 1), f"{r['name']}  {best} {held}/{len(ts)}", fill=(255, 255, 255))
        tiles.append(np.concatenate([np.asarray(bar), tile], 0))
        ren.close()
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles), 8)], 0)
    imageio.imwrite(path, grid)


if __name__ == "__main__":
    main(sys.argv[1:])
