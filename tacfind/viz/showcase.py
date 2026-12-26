"""Showcase of a trained collect-task policy (`scripts/evaluate.py --showcase`): every object of a split alone on the
table for a number of attempts, plus a few cluttered scenes; a per-object outcome table, one multi-view clip per
object and per cluttered scene (`render.showcase_views`: overview, side, a hand camera that keeps the forearm behind
the hand, a close grasp camera), and a contact sheet of the grasp view as the hold starts.

Not part of training. The policy acts through `Trainer.collect` in the env built from the run's own config; a
`Recorder` wraps `BinEnv.step` and keeps each world's episode outcomes and, every `stride` steps, its display state
(one host copy per step: fine on the CPU backend this runs on). Clips are rendered afterwards from the stored states,
only for the attempts shown. Clamp, hold and shake fields exist only with `collect.clamp` / `collect.shake` (v8 on);
older runs show them as zero.
"""

import json
import math
from pathlib import Path

import imageio
import numpy as np
import torch
from omegaconf import OmegaConf

from tacfind.envs.render import WorldRenderer, caption
from tacfind.train.stages import Stage
from tacfind.train.trainer import Trainer
from tacfind.viz.showcase_table import contact_sheet, failure_type, row, table_md

REPO = Path(__file__).resolve().parents[2]
CRF = 30  # x264 quality: four 480 x 360 views stay well under 1 MB per 10 s clip
ACC = ("force", "depth", "height", "hold", "strict", "drops", "hold_h", "travel", "off", "clamp", "carry")
SHOWN = {"heldout": "zero-shot"}  # display names of the splits in clip headers
SUMS = ("hold", "strict", "drops", "off", "clamp", "carry")  # summed per episode; the other accumulators: max


class Recorder:
    """Wraps `env.step`: the outcome of every finished episode per world and the display states of the first `keep`
    episodes of each world, every `stride` control steps.

    Args:
        env: the environment (collect task). keep: episodes per world whose frames are stored. stride: steps per frame.
    """

    def __init__(self, env, keep: int, stride: int):
        self.env, self.step, self.keep, self.stride = env, env.step, keep, stride
        z = lambda: torch.zeros(env.n, device=env.device)  # noqa: E731
        self.ep, self.len, self.touch_at = z().long(), z().long(), z().long() - 1
        self.acc = {k: z() for k in ACC}
        self.hold_xy = torch.full((env.n, 2), torch.nan, device=env.device)  # tcp where the hold started, m
        self.results = [[] for _ in range(env.n)]  # per world: one dict per finished episode
        self.frames = []  # dicts of (N, ...) CPU tensors + "ep" (N,), "t" (N,), "on" (N,) stored for that world
        env.step = self

    def close(self) -> None:
        """Unwrap `env.step`."""
        self.env.step = self.step

    def __call__(self, action: torch.Tensor):
        obs, reward, done, info = self.step(action)
        env, r, a = self.env, self.env.reading, self.acc
        get = lambda k: info.get(k, torch.zeros_like(reward)).float()  # noqa: E731
        force = r.get("force_raw", r["force"]) * r["valid"]  # (N, 5) unclipped pad force; new episode where done
        self.len += 1
        self.touch_at = torch.where((self.touch_at < 0) & info["sense"], self.len, self.touch_at)
        hold, h = get("hold_s") > 0, info["height"].amax(1)
        tcp_xy = env.sim.site_xpos[:, env.tcp_site, :2]
        self.hold_xy = torch.where((hold & self.hold_xy.isnan().any(1))[:, None], tcp_xy, self.hold_xy)
        travel = torch.nan_to_num((tcp_xy - self.hold_xy).norm(dim=1)) * ~done
        old = {"height": h, "hold": hold.float(), "strict": (hold & (get("c/lift_clamped_strict") > 0)).float(),
               "drops": get("c/hold_drop"), "hold_h": h * hold, "travel": travel, "off": info["dropped"].float(),
               "clamp": (get("clamp") > 0).float(), "carry": (info["m/lifted_frac"] > 0).float()}
        for k, v in old.items():
            a[k] = a[k] + v if k in SUMS else torch.maximum(a[k], v)
        for w in done.nonzero()[:, 0].tolist():  # readings of a finished world already show its next episode
            self.results[w].append(self._result(w, info))
        new = {"force": force.amax(1), "depth": self._depth()}
        for k in ACC:
            a[k] = torch.where(done, new.get(k, 0.0), torch.maximum(a[k], new[k]) if k in new else a[k])
        self.ep, self.len, self.touch_at = self.ep + done, self.len * ~done, torch.where(done, -1, self.touch_at)
        self.hold_xy[done] = torch.nan
        on = (env.t % self.stride == 0) & (self.ep < self.keep)
        if on.any():
            keep = ~done  # info fields of a finished world belong to its last episode
            st = {"qpos": env.sim.qpos, "tcp": env.sim.site_xpos[:, env.tcp_site], "pts": r["point_base"],
                  "pts_valid": r["valid"], "table_dz": env.robot_state, "force": force, "lift": info["r/lift"] * keep,
                  "carried": (info["m/lifted_frac"] > 0) & keep, "height": h * keep,
                  "clamp": (get("clamp") > 0) & keep, "strict": (get("c/lift_clamped_strict") > 0) & keep,
                  "hold": get("hold_s") * keep, "shake": get("shake_n") * keep,
                  "objs": torch.where(env.slot_valid, env.lib_of(env.active), -1)}
            self.frames.append({k: v.detach().cpu().clone() for k, v in st.items()}
                               | {"ep": self.ep.cpu().clone(), "t": env.t.cpu().clone(), "on": on.cpu()})
        return obs, reward, done, info

    def _depth(self) -> torch.Tensor:
        """(N,) deepest hand-object contact of the current state, m."""
        env, task = self.env, self.env.task
        c = env.sim.contacts()
        g = c["geom"]
        pair = c["valid"] & ((task.hand[g[:, 0]] & task.obj[g[:, 1]]) | (task.hand[g[:, 1]] & task.obj[g[:, 0]]))
        return torch.zeros(env.n, device=env.device).scatter_reduce(0, c["world"], (-c["dist"]).clamp(min=0) * pair,
                                                                    "amax")

    def _result(self, w: int, info: dict) -> dict:
        """Outcome of world w's episode that ended this step."""
        a, dt = {k: float(v[w]) for k, v in self.acc.items()}, self.env.cfg.timestep * self.env.cfg.substeps
        touch = int(self.touch_at[w])
        return {"success": bool(info["success"][w]), "steps": int(self.len[w]), "lifted": int(info["lifted"][w]),
                "first_touch_s": touch * dt if touch >= 0 else None, "peak_force": a["force"], "max_depth": a["depth"],
                "max_height": a["height"], "hold_s": a["hold"] * dt, "strict_hold_s": a["strict"] * dt,
                "hold_drops": int(a["drops"]), "hold_height": a["hold_h"], "hold_travel": a["travel"],
                "pushed_off": int(a["off"]), "clamp_s": a["clamp"] * dt, "carry_s": a["carry"] * dt,
                "timeout": int(self.len[w]) >= self.env.max_steps}


def build(cfg, split: str, n_envs: int, overrides: dict) -> Trainer:
    """Trainer (no run directory) on `split` with the run config + `overrides` (dotted keys); every world starts its
    first episode at t = 0. A run config without `render.showcase_views` / `find_views` gets the current defaults."""
    cfg = cfg.copy()
    for k, v in overrides.items():
        OmegaConf.update(cfg, k, v, merge=False)
    for views in ("showcase_views", "find_views"):
        if views not in cfg.env.render:
            cfg.env.render[views] = OmegaConf.load(REPO / "configs/env/bin.yaml").render[views]
    cfg.n_envs, cfg.env.stagger_start, cfg.live_port, cfg.gpus, cfg.resume = n_envs, False, None, None, None
    tr = Trainer(cfg, None, split)
    tr.model.set_trainable([])
    return tr


def play(tr: Trainer, rec: Recorder, deterministic: bool, episodes: int | None = None, steps: int | None = None):
    """Run the policy from a fresh reset until every world finished `episodes` episodes, or for `steps` steps."""
    tr.deterministic, tr.obs = deterministic, tr.env.reset()
    tr._store_obs(tr.T + tr.H - 1, tr.obs, None)
    stage = Stage("showcase", "policy", 0, [], {}, 0.0, 1, tr.cfg.perceive_chunk)
    iters = math.ceil((steps or tr.env.max_steps * episodes) / tr.T) + (0 if steps else 1)
    for it in range(iters):
        tr.collect(stage, it)
        if episodes and bool((rec.ep >= episodes).all()):
            break


def text(f: dict, w: int, dt: float, head: str, names: dict[int, str], hold_time: float) -> list[str]:
    """Caption lines of world w in a stored frame."""
    objs = [names[int(o)] for o in f["objs"][w] if o >= 0]
    yes = lambda b: "YES" if bool(b) else "no"  # noqa: E731
    return [f"{head}  t {int(f['t'][w]) * dt:5.2f} s  objects: {', '.join(objs)}",
            f"clamp {yes(f['clamp'][w])} (strict pad clamp {yes(f['strict'][w])})  hold {float(f['hold'][w]):3.1f}"
            f" / {hold_time:.1f} s  shake {float(f['shake'][w]):5.1f} N  carried {yes(f['carried'][w])}  height "
            f"{float(f['height'][w]) * 100:5.1f} cm  lift reward {float(f['lift'][w]):.2f}",
            "pad force N (unclipped)  " + "  ".join(f"{p} {v:5.1f}" for p, v in zip("TIMRP", f["force"][w].tolist()))]


class Clips:
    """Renders clips of stored frames with the showcase views (or the training views of an older config)."""

    def __init__(self, tr: Trainer, stride: int):
        rc, self.tr, self.dt = tr.env.cfg.render, tr, tr.env.cfg.timestep * tr.env.cfg.substeps
        group = "showcase_views" if hasattr(rc, "showcase_views") else "views"
        self.views = list(vars(getattr(rc, group)))
        self.ren, self.fps = WorldRenderer(tr.env, self.views, group), 1 / (self.dt * stride)
        self.names = {int(i): o.name for i, o in zip(tr.env.lib_ids.tolist(), tr.env.split_objects)}
        self.hold_time = tr.env.cfg.collect.hold_time

    def __call__(self, frames: list[dict], w: int, ep_range: range, head, path: Path) -> tuple[list, list[dict]]:
        """Write the clip of world w over episodes `ep_range` (`head(ep)`: first caption words); returns its images
        and their stored frames' fields of world w."""
        out, meta = [], []
        for f in frames:
            if f["on"][w] and int(f["ep"][w]) in ep_range:
                st = {k: f[k][w].numpy() for k in ("qpos", "tcp", "pts", "pts_valid", "table_dz")}
                out.append(caption(self.ren(w, st), text(f, w, self.dt, head(int(f["ep"][w])), self.names,
                                                         self.hold_time)))
                meta.append({k: float(f[k][w].float().max()) for k in ("hold", "clamp", "height", "carried")})
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(path, out, fps=self.fps, macro_block_size=1, codec="libx264", quality=None,
                         ffmpeg_params=["-crf", str(CRF), "-preset", "slow"])
        return out, meta

    def tile(self, images: list, meta: list[dict]) -> np.ndarray:
        """The grasp (else hand) view of the frame where the hold starts (else the first clamp, else the highest
        carried moment)."""
        k = next((i for i, m in enumerate(meta) if m["hold"] > 0), None)
        k = k if k is not None else next((i for i, m in enumerate(meta) if m["clamp"]), None)
        if k is None:
            k = int(np.argmax([m["height"] * m["carried"] for m in meta]))
        v, w = self.views.index("grasp" if "grasp" in self.views else "hand"), self.ren.renderer.width
        return images[k][:, v * w:(v + 1) * w]

    def close(self) -> None:
        self.ren.close()


def attempts_of(rec: Recorder, o: int, n_sets: int, attempts: int) -> list[tuple[int, int, dict]]:
    """(world, episode, result) of the first `attempts` attempts of object set o, ordered by episode then world."""
    worlds = range(o, rec.env.n, n_sets)
    return [(w, e, rec.results[w][e]) for e in range(max(map(len, rec.results))) for w in worlds
            if e < len(rec.results[w])][:attempts]


def score_split(cfg, out: Path, split: str, names: list[str], attempts: int, keep: int, stride: int, label: str,
                fail_below: float = 0.0):
    """All objects of `names` alone on the table, `attempts` each with the mean action (clips) and with sampled
    actions (rates only); objects with a success rate below `fail_below` also get a clip of a failed attempt
    (failures/<split>_<name>.mp4: the touched failure that got furthest). Returns the table rows and the
    contact-sheet tiles."""
    copies = max(1, cfg.n_envs // len(names))
    sp = SHOWN.get(split, split)
    tr = build(cfg, split, copies * len(names), {"env.objects.sets": [[n] for n in names], "env.n_active": [1, 1]})
    recs = {}
    for det in (False, True):  # sampled first: the mean-action recorder keeps its frames for the clips
        recs[det] = Recorder(tr.env, keep if det else 0, stride)
        play(tr, recs[det], det, episodes=math.ceil(attempts / copies))
        recs[det].close()
    clips, rows, tiles = Clips(tr, stride), [], []
    for o, name in enumerate(names):
        runs = attempts_of(recs[True], o, len(names), attempts)
        shown = [a for a in runs if a[1] < keep]
        w, e, r = next((a for a in shown if a[2]["success"]), None) or max(
            shown, key=lambda a: (a[2]["hold_s"], a[2]["max_height"]))
        tag = "SUCCESS" if r["success"] else "no success"
        clip = out / split / f"{name}.mp4"
        images, meta = clips(recs[True].frames, w, range(e, e + 1),
                             lambda _: f"{label}  {name} ({sp})  attempt {runs.index((w, e, r)) + 1}: {tag}", clip)
        tiles.append((name, tag, clips.tile(images, meta)))
        failed = [a for a in shown if not a[2]["success"]]
        if failed and sum(a[2]["success"] for a in runs) < fail_below * len(runs):
            w, e, r = max(failed, key=lambda a: (a[2]["first_touch_s"] is not None, a[2]["hold_s"], a[2]["max_height"]))
            clips(recs[True].frames, w, range(e, e + 1), lambda _: f"{label}  {name} ({sp})  attempt "
                  f"{runs.index((w, e, r)) + 1}: FAILURE", out / "failures" / f"{split}_{name}.mp4")
        rows.append(row(name, split, [x[2] for x in runs], [x[2] for x in attempts_of(recs[False], o, len(names),
                                                                                         attempts)], tr.env, clip, out,
                        tag))
    clips.close()
    tr.close()
    return rows, tiles


def clutter(cfg, out: Path, split: str, scenes: int, seconds: float, stride: int, label: str, n_active) -> list:
    """`scenes` worlds with n_active objects for `seconds`, episodes resetting after each success; one clip each."""
    sp = SHOWN.get(split, split)
    tr = build(cfg, split, scenes, {"env.objects.sets": None, "env.n_active": list(n_active)})
    rec = Recorder(tr.env, 10**6, stride)
    play(tr, rec, True, steps=round(seconds / (tr.env.cfg.timestep * tr.env.cfg.substeps)))
    rec.close()
    clips, info = Clips(tr, stride), []
    for w in range(scenes):
        res = rec.results[w]
        head = lambda e: f"{label}  clutter {w + 1} ({sp})  episode {e + 1}  successes so far " + str(  # noqa: E731
            sum(r["success"] for r in res[:e]))
        clips(rec.frames, w, range(10**6), head, out / "clutter" / f"clutter_{split}_{w + 1}.mp4")
        info.append({"scene": w + 1, "split": split, "episodes_finished": len(res),
                     "lifts": sum(r["success"] for r in res)})
    clips.close()
    tr.close()
    return info


def clutter_failures(cfg, out: Path, split: str, n: int, stride: int, label: str) -> list:
    """Failed episodes of the run's own 3-8-object scenes (normal starts): `n_envs` worlds play two episodes each;
    the first n failures are filmed (failures/clutter_<split>_<k>.mp4). Returns the episode and failure counts and
    the filmed failures' outcomes with their failure type."""
    sp = SHOWN.get(split, split)
    tr = build(cfg, split, cfg.n_envs, {"env.objects.sets": None})
    rec = Recorder(tr.env, 2, stride)
    play(tr, rec, True, episodes=2)
    rec.close()
    runs = [(w, e, r) for e in range(2) for w in range(tr.env.n) for r in rec.results[w][e:e + 1]]
    failed = [a for a in runs if not a[2]["success"]]
    clips, info = Clips(tr, stride), []
    for w, e, r in failed[:n]:
        k = len(info) + 1
        clips(rec.frames, w, range(e, e + 1), lambda _: f"{label}  standard scene ({sp})  episode {k}: FAILURE",
              out / "failures" / f"clutter_{split}_{k}.mp4")
        info.append({"clip": f"failures/clutter_{split}_{k}.mp4", "type": failure_type(r)} | r)
    types = {t: sum(failure_type(r) == t for *_, r in failed) for t in dict.fromkeys(map(failure_type,
                                                                                         (r for *_, r in failed)))}
    info = [{"episodes": len(runs), "failures": len(failed), "types": types}] + info
    clips.close()
    tr.close()
    return info


def showcase(cfg, out: Path, split: str, names: list[str] | None, attempts: int, keep: int, scenes: int,
             seconds: float, stride: int, label: str, n_active=(5, 8), fail_below: float = 0.0,
             clutter_fail: int = 0) -> None:
    """Score and film every object of `split` (or `names`) and `scenes` cluttered scenes into `out`: <split>/*.mp4,
    clutter/*.mp4, contact_sheet_<split>.png, results_<split>.json and results.md (every split scored in `out`);
    `clutter_fail` failed episodes of the standard scenes (`clutter_failures`; attempts 0: only those, into
    clutter_failures_<split>.json)."""
    out.mkdir(parents=True, exist_ok=True)
    if not attempts:  # only the standard-scene failures
        fails = clutter_failures(cfg, out, split, clutter_fail, stride, label)
        (out / f"clutter_failures_{split}.json").write_text(json.dumps(fails, indent=1))
        return
    if names is None:
        from tacfind.envs.objects import build_library, split_indices
        lib = build_library(cfg.env.objects, (REPO / cfg.env.assets).resolve())
        names = [lib[i].family for i in split_indices(cfg.env.objects, split)]
    out.mkdir(parents=True, exist_ok=True)
    rows, tiles = score_split(cfg, out, split, names, attempts, keep, stride, label, fail_below)
    contact_sheet(tiles, out / f"contact_sheet_{split}.png")
    scenes_info = clutter(cfg, out, split, scenes, seconds, stride, label, n_active) if scenes else []
    fails = clutter_failures(cfg, out, split, clutter_fail, stride, label) if clutter_fail else []
    (out / f"results_{split}.json").write_text(json.dumps({"label": label, "objects": rows, "clutter": scenes_info,
                                                           "clutter_failures": fails}, indent=1))
    every = [r for p in sorted(out.glob("results_*.json")) for r in json.loads(p.read_text())["objects"]]
    (out / "results.md").write_text(table_md(every))
    print(table_md(rows), json.dumps(scenes_info), flush=True)
