"""Showcase of a trained collect-task policy (`scripts/evaluate.py --showcase`): every object of a split alone on the
table for a number of attempts, plus a few cluttered scenes; a per-object outcome table, one three-view clip per
object and per cluttered scene, and a contact sheet of the hand view at the lift.

Not part of training. The policy acts through `Trainer.collect` in the env built from the run's own config; a
`Recorder` wraps `BinEnv.step` and keeps each world's episode outcomes and, every `stride` steps, its display state
(one host copy per step: fine on the CPU backend this runs on). Clips are rendered afterwards from the stored states,
only for the attempts shown.
"""

import json
import math
from pathlib import Path

import imageio
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

from tacfind.envs.render import WorldRenderer, caption
from tacfind.train.stages import Stage
from tacfind.train.trainer import Trainer

SHOWN = ("qpos", "tcp", "pts", "pts_valid", "lift", "carried", "force", "height", "objs")


class Recorder:
    """Wraps `env.step`: the outcome of every finished episode per world and the display states of the first `keep`
    episodes of each world, every `stride` control steps.

    Args:
        env: the environment (collect task). keep: episodes per world whose frames are stored. stride: steps per frame.
    """

    def __init__(self, env, keep: int, stride: int):
        self.env, self.step, self.keep, self.stride = env, env.step, keep, stride
        z = lambda: torch.zeros(env.n, device=env.device)  # noqa: E731
        self.ep, self.len, self.force, self.depth, self.height = z().long(), z().long(), z(), z(), z()
        self.results = [[] for _ in range(env.n)]  # per world: one dict per finished episode
        self.frames = []  # dicts of (N, ...) CPU tensors + "ep" (N,), "t" (N,), "on" (N,) stored for that world
        env.step = self

    def close(self) -> None:
        """Unwrap `env.step`."""
        self.env.step = self.step

    def __call__(self, action: torch.Tensor):
        obs, reward, done, info = self.step(action)
        env, r, task = self.env, self.env.reading, self.env.task
        force = (r.get("force_raw", r["force"]) * r["valid"]).amax(1)  # (N,) peak pad force this step, N
        c = env.sim.contacts()
        g = c["geom"]
        pair = c["valid"] & ((task.hand[g[:, 0]] & task.obj[g[:, 1]]) | (task.hand[g[:, 1]] & task.obj[g[:, 0]]))
        depth = torch.zeros(env.n, device=env.device).scatter_reduce(0, c["world"], (-c["dist"]).clamp(min=0) * pair,
                                                                     "amax")  # (N,) deepest hand-object contact, m
        self.len += 1
        self.height = torch.maximum(self.height, info["height"].amax(1))
        for w in done.nonzero()[:, 0].tolist():  # readings of a finished world already show its next episode
            self.results[w].append({"success": bool(info["success"][w]), "steps": int(self.len[w]),
                                    "lifted": int(info["lifted"][w]), "peak_force": float(self.force[w]),
                                    "max_depth": float(self.depth[w]), "max_height": float(self.height[w])})
        self.ep, self.len, self.height = self.ep + done, self.len * ~done, self.height * ~done
        self.force = torch.where(done, force, torch.maximum(self.force, force))
        self.depth = torch.where(done, depth, torch.maximum(self.depth, depth))
        on = (env.t % self.stride == 0) & (self.ep < self.keep)
        if on.any():
            st = {"qpos": env.sim.qpos, "tcp": env.sim.site_xpos[:, env.tcp_site], "pts": r["point_base"],
                  "pts_valid": r["valid"], "lift": info["r/lift"] * ~done, "carried": (info["m/lifted_frac"] > 0) & ~done,
                  "force": r.get("force_raw", r["force"]) * r["valid"], "height": info["height"].amax(1) * ~done,
                  "objs": torch.where(env.slot_valid, env.lib_of(env.active), -1)}
            self.frames.append({k: v.detach().cpu().clone() for k, v in st.items()}
                               | {"ep": self.ep.cpu().clone(), "t": env.t.cpu().clone(), "on": on.cpu()})
        return obs, reward, done, info


def build(cfg, split: str, n_envs: int, overrides: dict) -> Trainer:
    """Trainer (no run directory) on `split` with the run config + `overrides` (dotted keys); every world starts its
    first episode at t = 0."""
    cfg = cfg.copy()
    for k, v in overrides.items():
        OmegaConf.update(cfg, k, v, merge=False)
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


def text(frame: dict, w: int, dt: float, head: str, names: dict[int, str]) -> list[str]:
    """Caption lines of world w in a stored frame."""
    f = frame["force"][w].tolist()
    objs = [names[int(o)] for o in frame["objs"][w] if o >= 0]
    return [f"{head}  t {int(frame['t'][w]) * dt:5.2f} s  objects: {', '.join(objs)}",
            f"lift reward {float(frame['lift'][w]):.2f}  carried {bool(frame['carried'][w])}  height "
            f"{float(frame['height'][w]) * 100:5.1f} cm  pad force N " + " ".join(f"{p} {v:4.1f}" for p, v in
                                                                              zip("TIMRP", f))]


def render(tr: Trainer, ren: WorldRenderer, frames: list[dict], w: int, ep_range: range, head, path: Path,
           fps: float) -> tuple[list[np.ndarray], list[float]]:
    """Write the clip of world w over episodes `ep_range` (`head(ep)`: first caption words); returns its frames and
    in each the highest object's height (m), negative while nothing is carried."""
    dt, out, height = tr.env.cfg.timestep * tr.env.cfg.substeps, [], []
    names = {int(i): o.family for i, o in zip(tr.env.lib_ids.tolist(), tr.env.split_objects)}
    for f in frames:
        if f["on"][w] and int(f["ep"][w]) in ep_range:
            st = {k: f[k][w].numpy() for k in ("qpos", "tcp", "pts", "pts_valid")}
            out.append(caption(ren(w, st), text(f, w, dt, head(int(f["ep"][w])), names)))
            height.append(float(f["height"][w]) if f["carried"][w] else -1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, out, fps=fps, macro_block_size=1, quality=6)
    return out, height


def attempts_of(rec: Recorder, o: int, n_sets: int, attempts: int) -> list[tuple[int, int, dict]]:
    """(world, episode, result) of the first `attempts` attempts of object set o, ordered by episode then world."""
    worlds = range(o, rec.env.n, n_sets)
    return [(w, e, rec.results[w][e]) for e in range(max(map(len, rec.results))) for w in worlds
            if e < len(rec.results[w])][:attempts]


def score_split(cfg, out: Path, split: str, names: list[str], attempts: int, keep: int, stride: int, label: str):
    """All objects of `names` alone on the table, `attempts` each with the mean action (clips) and with sampled
    actions (rates only). Returns the table rows and the contact-sheet tiles."""
    copies = max(1, cfg.n_envs // len(names))
    per_world = math.ceil(attempts / copies)
    tr = build(cfg, split, copies * len(names), {"env.objects.sets": [[n] for n in names], "env.n_active": [1, 1]})
    recs = {}
    for det in (False, True):  # sampled first: the mean-action recorder keeps its frames for the clips
        recs[det] = Recorder(tr.env, keep if det else 0, stride)
        play(tr, recs[det], det, episodes=per_world)
        recs[det].close()
    ren, dt = WorldRenderer(tr.env, list(vars(tr.env.cfg.render.views))), tr.env.cfg.timestep * tr.env.cfg.substeps
    hand = list(vars(tr.env.cfg.render.views)).index("hand")
    rows, tiles = [], []
    for o, name in enumerate(names):
        runs = attempts_of(recs[True], o, len(names), attempts)
        ok = [r for _, _, r in runs if r["success"]]
        shown = [(w, e, r) for w, e, r in runs if e < keep]
        w, e, r = next((a for a in shown if a[2]["success"]), None) or max(shown, key=lambda a: a[2]["max_height"])
        tag = "SUCCESS" if r["success"] else "no lift"
        clip = out / split / f"{name}.mp4"
        frames, height = render(tr, ren, recs[True].frames, w, range(e, e + 1),
                        lambda _: f"{label}  {name} ({split})  attempt {runs.index((w, e, r)) + 1}: {tag}", clip,
                        1 / (dt * stride))
        # the lift as it starts (first carried frame 3 cm up: later the forearm hides the hand camera), or the highest
        pick = frames[next((k for k, h in enumerate(height) if h >= 0.03), int(np.argmax(height)))]
        tiles.append((name, tag, pick[:, hand * ren.renderer.width:(hand + 1) * ren.renderer.width]))
        sampled = attempts_of(recs[False], o, len(names), attempts)
        rows.append({"object": name, "split": split, "attempts": len(runs), "successes": len(ok),
                     "successes_sampled": sum(r["success"] for *_, r in sampled), "attempts_sampled": len(sampled),
                     "median_time_to_lift_s": float(np.median([r["steps"] for r in ok])) * dt if ok else None,
                     "peak_pad_force_n": max(r["peak_force"] for *_, r in runs),
                     "median_peak_pad_force_n": float(np.median([r["peak_force"] for *_, r in runs])),
                     "max_penetration_mm": max(r["max_depth"] for *_, r in runs) * 1e3,
                     "clip": str(clip.relative_to(out)), "clip_outcome": tag})
    ren.close()
    tr.close()
    return rows, tiles


def clutter(cfg, out: Path, split: str, scenes: int, seconds: float, stride: int, label: str, n_active) -> list:
    """`scenes` worlds with n_active objects for `seconds`, episodes resetting after each lift; one clip each."""
    tr = build(cfg, split, scenes, {"env.objects.sets": None, "env.n_active": list(n_active)})
    rec = Recorder(tr.env, 10**6, stride)
    dt = tr.env.cfg.timestep * tr.env.cfg.substeps
    play(tr, rec, True, steps=round(seconds / dt))
    rec.close()
    ren, info = WorldRenderer(tr.env, list(vars(tr.env.cfg.render.views))), []
    for w in range(scenes):
        res = rec.results[w]
        head = lambda e: f"{label}  clutter {w + 1} ({split})  episode {e + 1}  lifts so far " + str(  # noqa: E731
            sum(r["success"] for r in res[:e]))
        render(tr, ren, rec.frames, w, range(10**6), head, out / "clutter" / f"clutter_{split}_{w + 1}.mp4",
               1 / (dt * stride))
        info.append({"scene": w + 1, "split": split, "episodes_finished": len(res),
                     "lifts": sum(r["success"] for r in res)})
    ren.close()
    tr.close()
    return info


def contact_sheet(tiles: list, path: Path, cols: int = 8, scale: float = 0.5) -> None:
    """Grid image of the hand-view tiles (name, outcome, (H, W, 3)), each labelled."""
    h, w = (int(s * scale) for s in tiles[0][2].shape[:2])
    sheet = Image.new("RGB", (cols * w, math.ceil(len(tiles) / cols) * (h + 16)), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for k, (name, tag, img) in enumerate(tiles):
        x, y = k % cols * w, k // cols * (h + 16)
        sheet.paste(Image.fromarray(img).resize((w, h)), (x, y + 16))
        draw.text((x + 4, y + 2), f"{name}: {tag}", fill=(120, 230, 120) if tag == "SUCCESS" else (255, 120, 90))
    sheet.save(path)


def table_md(rows: list[dict]) -> str:
    """Markdown table of the rows, worst objects first within each split, with per-split totals."""
    lines = ["| object | split | attempts | lifts (mean action) | lifts (sampled) | median time to lift s | "
             "peak pad force N (max / median) | max penetration mm |", "|" + "---|" * 8]
    fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    for split in dict.fromkeys(r["split"] for r in rows):
        part = sorted((r for r in rows if r["split"] == split), key=lambda r: (r["successes"] / r["attempts"],
                                                                              r["object"]))
        for r in part:
            lines.append(f"| {r['object']} | {split} | {r['attempts']} | {r['successes']} | {r['successes_sampled']}"
                         f"/{r['attempts_sampled']} | {fmt(r['median_time_to_lift_s'])} | {r['peak_pad_force_n']:.1f}"
                         f" / {r['median_peak_pad_force_n']:.1f} | {r['max_penetration_mm']:.1f} |")
        n, s = sum(r["attempts"] for r in part), sum(r["successes"] for r in part)
        ns, ss = sum(r["attempts_sampled"] for r in part), sum(r["successes_sampled"] for r in part)
        lines.append(f"| **all {split}** | {split} | {n} | {s} ({s / n:.1%}) | {ss}/{ns} ({ss / ns:.1%}) | | | |")
    return "\n".join(lines) + "\n"


def showcase(cfg, out: Path, split: str, names: list[str] | None, attempts: int, keep: int, scenes: int,
             seconds: float, stride: int, label: str, n_active=(5, 8)) -> None:
    """Score and film every object of `split` (or `names`) and `scenes` cluttered scenes into `out`: <split>/*.mp4,
    clutter/*.mp4, contact_sheet_<split>.png, results_<split>.json and results.md (every split scored in `out`)."""
    if names is None:
        from tacfind.envs.objects import build_library, split_indices
        lib = build_library(cfg.env.objects, (Path(__file__).resolve().parents[2] / cfg.env.assets).resolve())
        names = [lib[i].family for i in split_indices(cfg.env.objects, split)]
    out.mkdir(parents=True, exist_ok=True)
    rows, tiles = score_split(cfg, out, split, names, attempts, keep, stride, label)
    contact_sheet(tiles, out / f"contact_sheet_{split}.png")
    scenes_info = clutter(cfg, out, split, scenes, seconds, stride, label, n_active) if scenes else []
    (out / f"results_{split}.json").write_text(json.dumps({"label": label, "objects": rows, "clutter": scenes_info},
                                                          indent=1))
    every = [r for p in sorted(out.glob("results_*.json")) for r in json.loads(p.read_text())["objects"]]
    (out / "results.md").write_text(table_md(every))
    print(table_md(rows), json.dumps(scenes_info), flush=True)
