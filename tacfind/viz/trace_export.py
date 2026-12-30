"""Writes one traced episode (`tacfind/viz/trace.py`) for the report page: a multi-view clip (one frame per control
step, overview, side and hand views) and one JSON of the per-step values the page draws.

Large per-step arrays (z_touch, touch tokens, attention, per-target-token values, z_diff, cosines to the whole
library) are stored as int8 with one scale per array and episode, base64-encoded (`quantize`): the page only colours
cells by them, and the quantisation step (scale / 127) is stated in the file. Scalars (b_hat, b, pad forces, cosines
to the scene objects) keep full precision; the best guesses (`top1` among the scene, `top1_lib` among the library)
come from the unquantised cosines.
"""

import base64
import json
from pathlib import Path

import imageio
import numpy as np
import torch

from tacfind.envs.render import WorldRenderer
from tacfind.networks.point_transformer import farthest_point_sample
from tacfind.networks.target_encoder import TargetCode
from tacfind.train.trainer import Trainer

CRF, GOP = 30, 10  # x264 quality; a key frame every 10 frames so the page's scrubber seeks quickly
CLOUD_POINTS = 512  # target cloud points drawn on the page
LARGE = ("z_touch", "tokens", "attn", "explained", "residual", "contrib", "z_diff", "sim_lib")
PADS = ("thumb", "index", "middle", "ring", "pinky")


def quantize(x: np.ndarray) -> dict:
    """Symmetric int8 code of an array: {"shape", "scale", "data" (base64 of int8 values)}; value = int8 * scale."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float32))
    scale = float(np.abs(x).max()) / 127 or 1.0
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return {"shape": list(x.shape), "scale": scale, "data": base64.b64encode(q.tobytes()).decode()}


def dequantize(code: dict) -> np.ndarray:
    """Inverse of `quantize` (to the int8 step)."""
    q = np.frombuffer(base64.b64decode(code["data"]), dtype=np.int8).astype(np.float32)
    return q.reshape(code["shape"]) * code["scale"]


def target_cloud(cloud: torch.Tensor, code: TargetCode) -> dict:
    """The target's cloud for drawing: `CLOUD_POINTS` points (farthest point sampling), centred like the encoder's
    token positions, each with the index of its nearest target token; positions in mm.

    Args:
        cloud: (P, 6) object-frame cloud [xyz m, normal]. code: the target's TargetCode row (tokens (M, C), pos (M, 3)
            centred, m).
    """
    xyz = cloud[:, :3] - cloud[:, :3].mean(0)
    keep = farthest_point_sample(xyz[None], min(CLOUD_POINTS, len(xyz)))[0]
    pts, centres = xyz[keep], code.pos
    return {"xyz": (pts * 1000).round().int().tolist(), "token": torch.cdist(pts, centres).argmin(1).tolist(),
            "centres": (centres * 1000).round().int().tolist()}


def render_clip(tr: Trainer, log, w: int, end: int, path: Path) -> list[str]:
    """Clip of world w's steps 0 .. end - 1, one frame per step, the run's showcase views (else training views)."""
    rc = tr.env.cfg.render
    group = "showcase_views" if hasattr(rc, "showcase_views") else "views"
    views = list(vars(getattr(rc, group)))
    ren, frames = WorldRenderer(tr.env, views, group), []
    for row in log.rows[:end]:
        frames.append(ren(w, {k: row[k][w].numpy() for k in ("qpos", "tcp", "pts", "pts_valid", "table_dz")}))
    ren.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    dt = tr.env.cfg.timestep * tr.env.cfg.substeps
    imageio.mimwrite(path, frames, fps=round(1 / dt), macro_block_size=1, codec="libx264", quality=None,
                     ffmpeg_params=["-crf", str(CRF), "-g", str(GOP), "-preset", "slow"])
    return views


def names_of(tr: Trainer) -> dict[int, str]:
    """{library index: object name} of the split."""
    return {int(i): o.family for i, o in zip(tr.env.lib_ids.tolist(), tr.env.split_objects)}


def write_episode(tr: Trainer, steps: list[dict], log, code: TargetCode, ep: dict, stats: dict, out: Path, split: str,
                  label: str) -> dict:
    """<split>_<kind>.mp4 and <split>_<kind>.json of one episode; returns the JSON's header (without per-step data).

    Per step k (the state after control step k, its history window): b_hat, b, touched / best-guess names (among the
    scene and among the library), cosines to the scene objects, pad contact flags, forces (N) and positions (mm, base
    frame), and the quantised arrays of `LARGE` (sim_lib: (S, n_lib), columns in the order of `library`); once: the
    split's library names and the target cloud with its token centres.
    """
    w, end, names = ep["world"], ep["end"], names_of(tr)
    key = f"{split}_{ep['kind']}"
    views = render_clip(tr, log, w, end, out / f"{key}.mp4")
    seq = steps[:end]
    get = lambda k: torch.stack([s[k][w] for s in seq]).float()  # noqa: E731  (S, ...)
    slots = [k for k, o in enumerate(ep["slots"]) if o >= 0]  # filled slots (an overlapping draw leaves a gap)
    scene, sim = [ep["slots"][k] for k in slots], get("sim")[:, slots]
    touched = get("touched").long().tolist()
    dt = tr.env.cfg.timestep * tr.env.cfg.substeps
    contact = get("pad_valid").bool()
    first = int(contact.any(1).float().argmax()) if contact.any() else None
    head = {"key": key, "split": split, "kind": ep["kind"], "label": label, "world": w, "steps": end, "dt": dt,
            "fps": round(1 / dt), "history": tr.H, "views": views, "clip": f"{key}.mp4", "data": f"{key}.json",
            "objects": [names[o] for o in scene], "target": names[ep["target"]], "lifted": names[ep["lifted"]],
            "first_contact_s": None if first is None else (first + 1) * dt, "selection": stats}
    lib_row, library = int(tr.lib_pos[ep["target"]]), [names[i] for i in tr.env.lib_ids.tolist()]
    body = {"b_hat": [round(v, 4) for v in get("b_hat").tolist()], "b": [round(v, 4) for v in get("b").tolist()],
            "touched": [names.get(i) for i in touched],
            "top1": [names[scene[int(r.argmax())]] if t >= 0 else None for r, t in zip(sim, touched)],
            "library": library, "top1_lib": [library[int(r.argmax())] if t >= 0 else None
                                             for r, t in zip(get("sim_lib"), touched)],
            "sim": [[round(v, 3) for v in r] for r in sim.tolist()], "pads": list(PADS),
            "pad_valid": contact.int().tolist(), "pad_force": [[round(v, 2) for v in r] for r in
                                                              (get("pad_force") * contact).tolist()],
            "pad_pos": (get("pad_pos") * contact[..., None] * 1000).round().int().tolist(),
            "q": {k: quantize(get(k).numpy()) for k in LARGE},
            "cloud": target_cloud(tr.clouds[lib_row].float(), code[lib_row])}
    (out / head["data"]).write_text(json.dumps(head | body, separators=(",", ":")))
    print(f"trace {key}: world {w}, {end} steps, target {head['target']}, lifted {head['lifted']}, "
          f"b_hat at the hold {ep['hold_b_hat']:.2f}", flush=True)
    return head


def write_index(out: Path, split: str, heads: list[dict], eps: list[dict], n_worlds: int) -> None:
    """trace_<split>.json: the written episodes' headers and the counts of the scan they were chosen from."""
    kinds = {k: sum(e["kind"] == k for e in eps) for k in ("target", "distractor")}
    (out / f"trace_{split}.json").write_text(json.dumps(
        {"split": split, "worlds": n_worlds, "lifts": kinds, "episodes": heads}, indent=1))
