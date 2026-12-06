"""Intermediate visualisation: a rollout video of one world (every camera of `render.views`, tiled) with a confidence
overlay and a caption band (and, for a memory policy, an inset of its spatial grid: `memory_inset`), optionally a
many-robot field video of the same steps (`render.field`), the metric curves figure and a per-object bar chart.

Rendering runs on the CPU from one world's state (`BinEnv.world_state`); nothing else leaves the env device.
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from tacfind.envs.field import FieldRenderer  # noqa: E402
from tacfind.envs.render import VideoRecorder, WorldRenderer, caption, overlay  # noqa: E402


class Clip:
    """A multi-view video of world `world` over the next `steps` env steps (may span several rollout iterations).

    Args:
        env: the environment. world: index of the rendered world. path: output mp4. steps: frames to record.
    """

    renderer: WorldRenderer | None = None  # one GL context per process, shared by all clips
    field: FieldRenderer | None = None

    def __init__(self, env, world: int, path: Path, steps: int):
        self.env, self.world, self.left, fc = env, world, steps, env.cfg.render.field
        dt = env.cfg.timestep * env.cfg.substeps
        self.rec = VideoRecorder(path, fps=1.0 / dt)
        self.field_rec = VideoRecorder(path.with_name(f"{path.stem}_field.mp4"), 1.0 / (dt * fc.stride)) if (
            fc.enabled) else None
        if Clip.renderer is None or Clip.renderer.env is not env:
            if Clip.renderer is not None:
                Clip.renderer.close()
                if Clip.field:
                    Clip.field = Clip.field.close()
            Clip.renderer = WorldRenderer(env, list(vars(env.cfg.render.views)))
        if fc.enabled and Clip.field is None:
            Clip.field = FieldRenderer(env)

    def add(self, bars: dict[str, float], lines: list[str], inset: np.ndarray | None = None) -> bool:
        """Render the current frame with `bars` (values in [0, 1]) over the first view, `inset` (an image) in the
        second view's top-left corner (the side view's sky; else the first view's top right) and `lines` in a
        caption band below. Returns True when complete."""
        frame = overlay(Clip.renderer(self.world), bars)
        if inset is not None:
            w = self.env.cfg.render.view_size[0]
            frame = paste(frame, inset, w + 6 if frame.shape[1] > w else w - inset.shape[1] - 6, 6)
        self.rec.add(caption(frame, lines))
        if self.field_rec and (len(self.rec.frames) - 1) % self.env.cfg.render.field.stride == 0:
            self.field_rec.add(caption(Clip.field(), lines[:1]))
        self.left -= 1
        return self.left <= 0

    def save(self) -> Path | None:
        """Write the mp4 (and the field mp4); None if no frame was recorded."""
        if self.field_rec and self.field_rec.frames:
            self.field_rec.save()
        return self.rec.save() if self.rec.frames else None


def paste(frame: np.ndarray, inset: np.ndarray, x: int, y: int) -> np.ndarray:
    """A copy of `frame` (H, W, 3) with `inset` (h, w, 3) at column x, row y (clipped to the frame)."""
    out = frame.copy()
    h, w = min(inset.shape[0], out.shape[0] - y), min(inset.shape[1], out.shape[1] - x)
    out[y:y + h, x:x + w] = inset[:h, :w]
    return out


def memory_inset(state: dict, w: int, cell: int = 9) -> np.ndarray:
    """Image of world row w of a spatial memory's display state (`SpatialMemory.state`): three G x G panels -
    "visited" (searched cells), "contact" (felt an object; red cross: a lifted object was set down there) and
    "conf" (conf_max: the matcher's highest confidence there, dark to yellow, the best value in the title; yellow
    frame: the best cell). The hand's cell
    is framed white. Cell (i, j) is drawn at row i, column j: the far side of the table (low x) at the top, the robot
    at the bottom, +y to the right (the robot's right).

    Args:
        state: tensors (B, G^2) "mem_visited" / "mem_contact" / "mem_conf" / "mem_rejected", (B,) "mem_hand" (-1:
            outside the grid). w: the row. cell: px per cell.
    Returns:
        (16 + G cell + 4, 3 G cell + 16, 3) uint8.
    """
    get = lambda k: state[k][w].detach().float().cpu().numpy()  # noqa: E731
    vis, con, conf, rej = (get(f"mem_{k}") for k in ("visited", "contact", "conf", "rejected"))
    g, hand = int(round(len(vis) ** 0.5)), int(get("mem_hand"))
    best = int(conf.argmax()) if conf.max() > 0 else -1
    side = g * cell
    img = Image.new("RGB", (3 * side + 16, side + 20), (18, 22, 28))
    d = ImageDraw.Draw(img)
    cmap = matplotlib.colormaps["viridis"]
    for p, title in enumerate(("visited", "contact", f"conf {conf.max():.2f}")):
        x0, y0 = 4 + p * (side + 4), 16
        d.text((x0, 2), title, fill=(230, 233, 239))
        for c in range(g * g):
            x, y = x0 + (c % g) * cell, y0 + (c // g) * cell
            fill = [(86, 180, 233) if vis[c] else (45, 50, 60), (230, 159, 0) if con[c] else (45, 50, 60),
                    tuple(int(255 * u) for u in cmap(float(conf[c]))[:3]) if conf[c] > 0 else (45, 50, 60)][p]
            d.rectangle([x, y, x + cell - 2, y + cell - 2], fill=fill)
            if p > 0 and rej[c]:
                d.line([x, y, x + cell - 2, y + cell - 2], fill=(213, 94, 0), width=2)
                d.line([x, y + cell - 2, x + cell - 2, y], fill=(213, 94, 0), width=2)
            if c == best and p == 2:
                d.rectangle([x - 1, y - 1, x + cell - 1, y + cell - 1], outline=(240, 228, 66))
            if c == hand:
                d.rectangle([x - 1, y - 1, x + cell - 1, y + cell - 1], outline=(255, 255, 255))
    return np.asarray(img)


PER_OBJECT = "lift_obj/"  # per-object scalars: a bar chart (`plot_per_object`), not one curve panel each
DATA_OBJECT, HELDOUT_OBJECT = "data_obj/", "heldout_obj/"  # share of touched windows per (zero-shot) object
BARS = {PER_OBJECT: ("lift_per_object.png", "lift success rate"),  # prefix -> figure file, y label
        DATA_OBJECT: ("data_per_object.png", "share of touched windows"),
        HELDOUT_OBJECT: ("heldout_data_per_object.png", "share of touched windows (zero-shot)")}


def plot_curves(records: list[dict], path: Path) -> None:
    """One panel per `group/name` scalar against environment steps; stage changes as dotted vertical lines.

    Args:
        records: metrics.jsonl rows. path: output png.
    """
    keys = sorted({k for r in records for k, v in r.items() if "/" in k and v is not None
                   and not k.startswith(tuple(BARS))})
    if not keys:
        return
    cols = min(4, len(keys))
    rows = math.ceil(len(keys) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.6 * rows), squeeze=False)
    bounds = [r["step"] for a, r in zip(records, records[1:]) if a["stage"] != r["stage"]]
    for ax, key in zip(axes.flat, keys):
        pts = [(r["step"], r[key]) for r in records if r.get(key) is not None]
        ax.plot(*zip(*pts), lw=1.2, marker="." if len(pts) < 20 else None)
        for b in bounds:
            ax.axvline(b, color="0.6", ls=":", lw=0.8)
        ax.set_title(key, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    fig.suptitle(" | ".join(dict.fromkeys(r["stage"] for r in records)), fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.04, top=1 - 0.8 / (2.6 * rows), wspace=0.3, hspace=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def plot_per_object(records: list[dict], path: Path, prefix: str = PER_OBJECT, last: int = 10) -> None:
    """Bar chart of every `<prefix><name>` scalar (`BARS`), averaged over the last `last` records that have it.

    Args:
        records: metrics.jsonl rows. path: output png. prefix: key prefix, e.g. "lift_obj/".
    """
    keys = sorted({k for r in records for k in r if k.startswith(prefix)})
    means = {}
    for k in keys:
        vals = [r[k] for r in records if r.get(k) is not None][-last:]
        means[k[len(prefix):]] = sum(vals) / len(vals) if vals else 0.0
    if not means:
        return
    fig, ax = plt.subplots(figsize=(max(6.0, 0.28 * len(means)), 3.2))
    ax.bar(range(len(means)), list(means.values()))
    ax.set_xticks(range(len(means)), list(means), rotation=90, fontsize=7)
    ax.set_ylabel(BARS[prefix][1], fontsize=8)
    ax.set_title(f"per object: {BARS[prefix][1]} (mean of the last {last} records, step {records[-1]['step']})",
                 fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
