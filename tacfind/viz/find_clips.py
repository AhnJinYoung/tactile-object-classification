"""Episode clips of the target-finding evaluation (`tacfind/train/find_eval.py`): typical episodes of chosen outcomes,
rendered from the stored display states in three views (overview, side, hand close-up) with the confidence bar, the
target (green marker; or, when it is not on the table, its name in the caption and a small rendering of its shape),
the touched object and, over the last 1.5 s, the outcome. Real speed (one frame per `stride` control steps).

Typical, not cherry-picked: among the filmed episodes of an outcome, those closest to the condition's median number
of touched objects, then to its median episode length; a target-absent false pick first shows the most common
(absent target -> picked object) pair of the whole condition when a filmed episode has it.
"""

from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw

from tacfind.envs.render import WorldRenderer, caption, overlay

VIEWS = ("overview", "side", "hand")
OUTCOME = {"target": (0,), "other": (1,), "none": (2,), "fail": (3,), "pick": (0, 1)}
TEXT = {0: "TARGET PICKED (success)", 1: "WRONG PICK", 2: "NO PICK (time limit)", 3: "FAILURE (wedge / force)"}
ABSENT_TEXT = {1: "FALSE PICK (the target is not on the table)", 2: "NO PICK: correct rejection (searched to the end)"}
HOLD_END = 15  # frames the last frame is held with the outcome (1.5 s at 10 fps)
CRF = 32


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


class ClipWriter:
    """Renders one world's stored frames of one episode into an mp4 with the find captions."""

    def __init__(self, tr, names: dict[int, str], label: str, split: str):
        self.env, self.names, self.label, self.split = tr.env, names, label, split
        self.ren = WorldRenderer(tr.env, list(VIEWS), "showcase_views")
        self.dt = tr.env.cfg.timestep * tr.env.cfg.substeps

    def __call__(self, frames: list[dict], w: int, e: int, row: dict, path: Path, stride: int) -> int:
        """Write world w's episode e; returns the number of frames."""
        present, nm = bool(row["present"]), lambda j: self.names.get(int(j), "-")  # noqa: E731
        objs = ", ".join(nm(j) for j in row["scene"] if j >= 0)
        inset = None if present else cloud_inset(self.env.clouds[int(row["target"])].cpu().numpy())
        end = (TEXT if present else ABSENT_TEXT).get(int(row["outcome"]), TEXT[3])
        if int(row["outcome"]) == 1:
            end += f": {nm(row['picked'])}"
        images = []
        for f in (f for f in frames if f["on"][w] and int(f["ep"][w]) == e):
            st = {k: f[k][w].numpy() for k in ("qpos", "tcp", "pts", "pts_valid", "active_body", "target_slot",
                                                 "target_lib", "target_present")}
            img = overlay(self.ren(w, st), {"confidence": float(f["conf"][w])})
            if inset is not None:
                img = img.copy()
                img[-inset.shape[0] - 8:-8, 8:8 + inset.shape[1]] = inset
            touched = int(f["touched"][w])
            tag = "" if touched < 0 else " (TARGET)" if present and touched == int(row["target"]) else \
                " (not the target)"
            lines = [f"{self.label}  {self.split} objects  t {int(f['t'][w]) * self.dt:4.1f} s  objects: {objs}",
                     f"target: {nm(row['target'])} (green marker)" if present else
                     f"TARGET NOT ON THE TABLE: {nm(row['target'])} (its shape: inset, lower left)",
                     f"touching: {nm(touched) if touched >= 0 else '-'}{tag}  confidence {float(f['conf'][w]):.2f}  "
                     f"carried {'yes' if bool(f['carried'][w]) else 'no'}  hold {float(f['hold'][w]):.1f} s"]
            images.append((img, lines))
        if not images:
            return 0
        images += [images[-1]] * HOLD_END
        out = [caption(img, lines + [f"END: {end}" if k >= len(images) - HOLD_END - 10 else ""])
               for k, (img, lines) in enumerate(images)]
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(path, out, fps=1 / (self.dt * stride), macro_block_size=1, codec="libx264", quality=None,
                         ffmpeg_params=["-crf", str(CRF), "-preset", "slow"])
        return len(out)

    def close(self) -> None:
        self.ren.close()


def write_clips(tr, recs: dict, res: dict, clips: dict[str, int], out: Path, split: str, label: str,
                names: dict[int, str]) -> list[dict]:
    """Film the requested typical episodes of the mean-action rollouts `recs` {absent: FindRecorder}.

    Returns:
        one dict per clip: file (relative to `out`), condition, outcome, objects, why it was chosen.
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
            row = {c: ep[c][r] for c in ep}
            file = f"clips/{split}_{key}_{k + 1}.mp4"
            if not writer(rec.frames, int(row["world"]), int(row["ep"]), row, out / file, rec.stride):
                continue
            common = pair is not None and cond == "absent" and (int(row["target"]), int(row["picked"])) == pair
            shown.append({"file": file, "split": split, "condition": cond, "outcome": int(row["outcome"]),
                          "target": names.get(int(row["target"])), "picked": names.get(int(row["picked"])),
                          "objects": [names.get(int(j)) for j in row["scene"] if j >= 0],
                          "touched": int(row["touched"]), "t_end": float(row["t_end"]),
                          "why": "the most common confused pair" if common else
                          "closest to the median objects touched and episode length of its outcome"})
            print(f"clip {file}: {shown[-1]}", flush=True)
    writer.close()
    return shown
