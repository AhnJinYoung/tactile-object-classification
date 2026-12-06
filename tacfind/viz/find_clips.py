"""Episode clips of the target-finding evaluation (`tacfind/train/find_eval.py`): typical episodes of chosen outcomes,
rendered from the stored display states in three views (overview, side, hand close-up; `render.find_views`) above the
live panels of `find_panels.py` (confidence, cosine of e_touch to the library, scene objects vs the target, state
strip with z_diff), the settings as badges and, over the last 1.5 s, the outcome; a memory actor's grid (visited,
contact, confidence) is an inset in the overview. Real speed (one frame per `stride`
control steps), 1280 x 720.

Typical, not cherry-picked: among the filmed episodes of an outcome, those closest to the condition's median number
of touched objects, then to its median episode length; a target-absent false pick first shows the most common
(absent target -> picked object) pair of the whole condition when a filmed episode has it.
"""

from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from tacfind.envs.render import WorldRenderer
from tacfind.train.viz import memory_inset, paste
from tacfind.viz import find_panels as fp

VIEWS = ("overview", "side", "hand")
VIEW_SIZE = [416, 296]  # px per view: three across a 1280 px frame
OUTCOME = {"target": (0,), "other": (1,), "none": (2,), "fail": (3,), "pick": (0, 1)}
TEXT = {0: ("success", "TARGET PICKED (success)", fp.GREEN), 1: ("wrong pick", "WRONG PICK: {}", fp.RED),
        2: ("timeout", "NO PICK by the {:.0f} s limit (timeout)", fp.AMBER), 3: ("failure", "FAILURE (wedge / force)",
                                                                              fp.RED)}
ABSENT_TEXT = {1: ("false pick", "FALSE PICK: {} (the target is not on the table)", fp.RED),
               2: ("correct rejection", "NO PICK: correct rejection", fp.GREEN), 3: TEXT[3]}
SHORT = {0: "TARGET PICKED", 1: "{}: {}", 2: "NO PICK: {}", 3: "FAILURE"}  # header badge: "<OUTCOME>: <detail>"
HOLD_END = 15  # frames the last frame is held with the outcome (1.5 s at 10 fps)
SEARCH_END_S = 5.0  # "searched to the end" only with contact in the last 5 s
CRF = 30


def cloud_inset(cloud: np.ndarray, size: int = 96) -> np.ndarray:
    """Small shaded point rendering (size, size, 3) uint8 of an object cloud (P, 6) [xyz m, unit normal]."""
    az, el = np.radians(35.0), np.radians(25.0)
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    p, n = cloud[:, :3] @ (rx @ rz).T, cloud[:, 3:] @ (rx @ rz).T  # camera looks along +y, z up
    p = p - p.mean(0)
    scale = (size - 16) / max(2 * np.abs(p[:, [0, 2]]).max(), 1e-6)
    shade = 0.35 + 0.65 * np.clip(n @ np.array([-0.3, -0.8, 0.5]) / np.linalg.norm([-0.3, -0.8, 0.5]), 0, 1)
    img = Image.new("RGB", (size, size), (235, 235, 235))
    draw = ImageDraw.Draw(img)
    for k in np.argsort(-p[:, 1]):  # far first
        x, y, c = size / 2 + p[k, 0] * scale, size / 2 - p[k, 2] * scale, int(40 + 180 * shade[k])
        draw.rectangle([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(c, c // 2 + 60, 40))
    draw.rectangle([0, 0, size - 1, size - 1], outline=(255, 255, 255))
    return np.asarray(img)


def choose(ep: dict, outcomes: tuple, n: int, film: int, keep: int, first_pair: tuple | None) -> list[int]:
    """Row indices of n typical filmed episodes with an outcome in `outcomes` (see the module docstring)."""
    rows = np.flatnonzero(np.isin(ep["outcome"], outcomes))
    if not len(rows):
        return []
    med_touch, med_t = np.median(ep["touched"][rows]), np.median(ep["t_end"][rows])
    filmed = [int(r) for r in rows if ep["world"][r] < film and ep["ep"][r] < keep]
    filmed.sort(key=lambda r: (abs(ep["touched"][r] - med_touch), abs(ep["t_end"][r] - med_t), r))
    pair = [r for r in filmed if first_pair and (ep["target"][r], ep["picked"][r]) == first_pair][:1]
    return (pair + [r for r in filmed if r not in pair])[:n]


def runs(x: np.ndarray) -> list[tuple[int, int]]:
    """[start, end] frame index pairs of the True runs of a bool series (S,)."""
    edges = np.flatnonzero(np.diff(np.r_[0, x.astype(int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def end_text(row: dict, nm) -> tuple[str, str, tuple]:
    """(outcome word, end text, colour) of an episode record."""
    present, outcome = bool(row["present"]), int(row["outcome"])
    word, text, colour = (TEXT if present else ABSENT_TEXT).get(outcome, TEXT[3])
    return word, text.format(nm(row["picked"]).replace("_", " ") if outcome == 1 else float(row["t_end"])), colour


class ClipWriter:
    """Renders one world's stored frames of one episode into an mp4 with the live panels (`find_panels.py`).

    Args:
        tr: the find trainer. names: {library index: name}. label: "<run name> <ckpt>". split: "train" | "heldout".
    """

    def __init__(self, tr, names: dict[int, str], label: str, split: str):
        self.env, self.names, self.split = tr.env, names, split
        self.version = label.split("_")[0]
        m = tr.model
        self.actor = "blind control" if m.blind else "shape code" if m.direct else "memory + scene set" if (
            m.spatial and m.scene_set) else "memory" if m.spatial else "scene set" if m.scene_set else "perception"
        self.ren = WorldRenderer(tr.env, list(VIEWS), "find_views")
        c = tr.env.cfg
        self.dt = c.timestep * c.substeps
        self.hold_time = float(getattr(c, "collect", c).hold_time)  # the pick's hold (info "hold_s")
        self.lib = [int(j) for j in tr.env.lib_ids]  # column order of the stored cosines
        with torch.no_grad():
            zn = F.normalize(tr.model.encode_target(tr.clouds).z.float(), dim=-1)
        self.shape = (zn @ zn.T).cpu().numpy()  # (L, L) shape-code cosines

    def episode(self, fs: list[dict], w: int, row: dict, stride: int) -> dict:
        """The panels' input: world w's series over the frames `fs` of one episode plus the episode's facts."""
        nm = lambda j: self.names.get(int(j), "-")  # noqa: E731
        g = lambda k: np.stack([f[k][w].numpy() for f in fs])  # noqa: E731
        slots = [i for i, j in enumerate(row["scene"]) if j >= 0]
        scene, target, present = [int(row["scene"][i]) for i in slots], int(row["target"]), bool(row["present"])
        touched, up, cos = g("touched"), g("up")[:, slots], g("cos_lib")
        jt = self.lib.index(target)
        on = touched[:, None] == np.array(scene)[None]  # (S, K) the touched object
        idx = np.arange(len(fs))
        src = np.maximum.accumulate(np.where(touched >= 0, idx, -1))
        last = np.maximum.accumulate(np.where(on, idx[:, None], -1), 0)  # (S, K) last frame touching each object
        touch_cos = np.where(last >= 0, cos[last.clip(0), jt], np.nan)
        events = [(a, "lift") for r in range(len(slots)) for a, _ in runs(up[:, r])]
        events += [(b + 1, "release") for r in range(len(slots)) for _, b in runs(up[:, r]) if b + 1 < len(fs)]
        if int(row["outcome"]) in (0, 1):
            events.append((len(fs) - 1, "pick"))
        word, text, colour = end_text(row, nm)
        outcome = int(row["outcome"])
        detail = text.split(" (")[0].split(": ") if outcome == 1 else [word]  # ["FALSE PICK", "mug"]
        short = SHORT.get(outcome, SHORT[3]).format(*detail)
        lc, t_end = float(row["last_contact"]), float(row["t_end"])
        zdiff = g("z_diff")
        scene_set = {"b_scene": g("b_scene")[:, slots], "rel": g("rel")} if "b_scene" in fs[0] else {}
        return {"version": self.version, "actor": self.actor, "names": self.names, "lib": self.lib,
                "n_lib": len(self.lib), "split_word": "training" if self.split == "train" else "zero-shot",
                "target": target, "target_name": nm(target), "present": present, "scene": scene,
                "outcome": int(row["outcome"]), "t": g("t") * self.dt, "t_end": t_end, "steps": len(fs),
                "conf": g("conf"), "touched": touched, "hold": g("hold"), "hold_time": self.hold_time, "up": up,
                "carried_obj": np.where(up.any(1), np.array(scene)[up.argmax(1)], -1), "cos": cos,
                "order": np.argsort(-cos, 1, kind="stable"), "src": src, "touch_cos": touch_cos,
                "seen": np.maximum.accumulate(on, 0),
                "lifts": np.cumsum(np.diff(up.astype(int), axis=0, prepend=0) > 0, 0),
                "shape_scene": self.shape[jt, [self.lib.index(j) for j in scene]], "events": sorted(events),
                "spans": [(a, b, present and scene[r] == target) for r in range(len(slots)) for a, b in runs(up[:, r])],
                "zdiff": zdiff, "z_scale": float(np.percentile(np.abs(zdiff), 99)) or 1.0,
                "znorm": np.linalg.norm(zdiff, axis=1), "end": (text, colour), "end_short": short,
                "no_pick": outcome == 2,
                "contact_note": "no contact in this episode" if lc <= 0 else f"last contact at {lc:.1f} s" + (
                    ", searched to the end" if outcome == 2 and t_end - lc <= SEARCH_END_S else ""),
                "blind_note": "the actor does not receive these" if self.actor in ("blind control", "shape code")
                else "", "word": word} | scene_set

    def __call__(self, frames: list[dict], w: int, e: int, row: dict, path: Path, stride: int) -> dict | None:
        """Write world w's episode e; returns the per-frame facts of the clip metadata (None: no frames)."""
        fs = [f for f in frames if f["on"][w] and int(f["ep"][w]) == e]
        if not fs:
            return None
        ep = self.episode(fs, w, row, stride)
        inset = None if ep["present"] else cloud_inset(self.env.clouds[ep["target"]].cpu().numpy(), 80)
        path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(path, fps=1 / (self.dt * stride), codec="libx264", quality=None, macro_block_size=1,
                                pixelformat="yuv420p", ffmpeg_params=["-crf", str(CRF), "-preset", "slow",
                                                                      "-movflags", "+faststart"]) as out:
            for k, f in enumerate(fs):
                st = {key: f[key][w].numpy() for key in ("qpos", "tcp", "pts", "pts_valid", "active_body",
                                                         "target_slot", "target_lib", "target_present")}
                img = self.ren(w, st)
                tiles = [img[:, i * VIEW_SIZE[0]:(i + 1) * VIEW_SIZE[0]].copy() for i in range(len(VIEWS))]
                if inset is not None:
                    tiles[0][-inset.shape[0] - 6:-6, 6:6 + inset.shape[1]] = inset
                    ImageDraw.Draw(im := Image.fromarray(tiles[0])).text((92, tiles[0].shape[0] - 22),
                                                                         "absent target's shape", fill=(255, 255, 255))
                    tiles[0] = np.asarray(im)
                if "mem_visited" in f:  # memory actor: its grid in the overview's top-right corner
                    grid = memory_inset(f, w, 7)
                    tiles[0] = paste(tiles[0], grid, VIEW_SIZE[0] - grid.shape[1] - 4, 4)
                img = fp.frame(ep, k, tiles)
                for _ in range(1 + HOLD_END * (k == len(fs) - 1)):
                    out.append_data(img)
        seen = ep["seen"][-1]
        return {"objects_touched": [self.names.get(j) for j, s in zip(ep["scene"], seen) if s],
                "objects_lifted": [self.names.get(j) for j, n in zip(ep["scene"], ep["lifts"][-1]) if n > 0],
                "outcome_text": ep["word"], "end_text": ep["end"][0], "contact_note": ep["contact_note"]}

    def close(self) -> None:
        self.ren.close()


def clip_meta(row: dict, names: dict[int, str], file: str, split: str, version: str, actor: str, why: str) -> dict:
    """The clip's metadata entry (eval_<split>.json "clips"); keys before "version" are the original ones."""
    name = lambda j: names.get(int(j)) if int(j) >= 0 else None  # noqa: E731
    return {"file": file, "split": split, "condition": "present" if bool(row["present"]) else "absent",
            "outcome": int(row["outcome"]), "target": name(row["target"]), "picked": name(row["picked"]),
            "objects": [name(j) for j in row["scene"] if j >= 0], "touched": int(row["touched"]),
            "t_end": float(row["t_end"]), "why": why, "version": version, "actor": actor,
            "target_present": bool(row["present"]), "conf_end": round(float(row["conf_end"]), 4),
            "last_contact": round(float(row["last_contact"]), 2), "world": int(row["world"]), "episode": int(row["ep"])}


def film(writer: ClipWriter, rec, r: int, ep: dict, out: Path, file: str, why: str) -> dict | None:
    """Film record row r of `ep` (from `rec.records()`) into out/file; returns its metadata (None: not filmed)."""
    row = {c: ep[c][r] for c in ep}
    facts = writer(rec.frames, int(row["world"]), int(row["ep"]), row, out / file, rec.stride)
    if facts is None:
        return None
    meta = clip_meta(row, writer.names, file, writer.split, writer.version, writer.actor, why) | facts
    print(f"clip {file}: {meta}", flush=True)
    return meta


def write_clips(tr, recs: dict, res: dict, clips: dict[str, int], out: Path, split: str, label: str,
                names: dict[int, str]) -> list[dict]:
    """Film the requested typical episodes of the mean-action rollouts `recs` {absent: FindRecorder}.

    Returns:
        one metadata dict per clip (`clip_meta` + the facts of `ClipWriter.__call__`).
    """
    writer, shown = ClipWriter(tr, names, label, split), []
    top = (res["conditions"].get("absent_mean", {}).get("absent") or {}).get("top_pairs") or []
    lookup = {v: k for k, v in names.items()}
    pair = (lookup.get(top[0]["absent"]), lookup.get(top[0]["picked"])) if top else None
    for key, n in clips.items():
        cond, outcome = key.split("_")
        rec = recs.get(cond == "absent")
        if rec is None:
            continue
        ep, _ = rec.records()
        for k, r in enumerate(choose(ep, OUTCOME[outcome], n, rec.film, rec.keep, pair if cond == "absent" else None)):
            common = pair is not None and cond == "absent" and (int(ep["target"][r]), int(ep["picked"][r])) == pair
            meta = film(writer, rec, r, ep, out, f"clips/{split}_{key}_{k + 1}.mp4",
                        "the most common confused pair" if common else
                        "closest to the median objects touched and episode length of its outcome")
            shown += [meta] if meta else []
    writer.close()
    return shown
