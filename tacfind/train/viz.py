"""Intermediate visualisation: a rollout video of one world (every camera of `render.views`, tiled) with a confidence
overlay and a caption band, the metric curves figure and a per-object bar chart.

Rendering runs on the CPU from one world's state (`BinEnv.world_state`); nothing else leaves the env device.
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tacfind.envs.render import VideoRecorder, WorldRenderer, caption, overlay  # noqa: E402


class Clip:
    """A multi-view video of world `world` over the next `steps` env steps (may span several rollout iterations).

    Args:
        env: the environment. world: index of the rendered world. path: output mp4. steps: frames to record.
    """

    renderer: WorldRenderer | None = None  # one GL context per process, shared by all clips

    def __init__(self, env, world: int, path: Path, steps: int):
        self.env, self.world, self.left = env, world, steps
        self.rec = VideoRecorder(path, fps=1.0 / (env.cfg.timestep * env.cfg.substeps))
        if Clip.renderer is None or Clip.renderer.env is not env:
            if Clip.renderer is not None:
                Clip.renderer.close()
            Clip.renderer = WorldRenderer(env, list(vars(env.cfg.render.views)))

    def add(self, bars: dict[str, float], lines: list[str]) -> bool:
        """Render the current frame with `bars` (values in [0, 1]) over the first view and `lines` in a caption band
        below. Returns True when complete."""
        self.rec.add(caption(overlay(Clip.renderer(self.world), bars), lines))
        self.left -= 1
        return self.left <= 0

    def save(self) -> Path | None:
        """Write the mp4 (None if no frame was recorded)."""
        return self.rec.save() if self.rec.frames else None


PER_OBJECT = "lift_obj/"  # per-object scalars: a bar chart (`plot_per_object`), not one curve panel each


def plot_curves(records: list[dict], path: Path) -> None:
    """One panel per `group/name` scalar against environment steps; stage changes as dotted vertical lines.

    Args:
        records: metrics.jsonl rows. path: output png.
    """
    keys = sorted({k for r in records for k, v in r.items() if "/" in k and v is not None
                   and not k.startswith(PER_OBJECT)})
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


def plot_per_object(records: list[dict], path: Path, last: int = 10) -> None:
    """Bar chart of every `lift_obj/<name>` scalar, averaged over the last `last` records that have it.

    Args:
        records: metrics.jsonl rows. path: output png.
    """
    keys = sorted({k for r in records for k in r if k.startswith(PER_OBJECT)})
    means = {}
    for k in keys:
        vals = [r[k] for r in records if r.get(k) is not None][-last:]
        means[k[len(PER_OBJECT):]] = sum(vals) / len(vals) if vals else 0.0
    if not means:
        return
    fig, ax = plt.subplots(figsize=(max(6.0, 0.28 * len(means)), 3.2))
    ax.bar(range(len(means)), list(means.values()))
    ax.set_xticks(range(len(means)), list(means), rotation=90, fontsize=7)
    ax.set_ylabel("lift success rate", fontsize=8)
    ax.set_title(f"per-object lift success (mean of the last {last} records, step {records[-1]['step']})", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
