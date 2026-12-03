"""Explainer videos of traced episodes (files of `scripts/evaluate.py --trace`, `tacfind/viz/trace_export.py`): the
recorded multi-view clip with recorded per-step values drawn around it, one mp4 that plays scenarios A, B, C after one
another, each after a title card. Composed on the CPU from the clips and JSONs only (no simulation).

Two layouts, one module each: "recognition" (`trace_video_recognition.py`: how recognition is scored, the top 5 of the
library by cosine, the confidence and a running tally; for the report page) and "pipeline"
(`trace_video_pipeline.py`: the page block "How a touch becomes a confidence" as a 16:9 video for slides). Entry point:
    python -m tacfind.report.trace <version> [<trace dir>] --video recognition|pipeline [--out <mp4>]
"""

import importlib
import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from tacfind.viz.trace_export import dequantize

SCENARIOS = (("train_target", "A"), ("train_distractor", "B"), ("heldout_target", "C"))  # play order
TITLE_S = 2.0  # title card before each scenario, s
LAYOUTS = {"recognition": "tacfind.viz.trace_video_recognition", "pipeline": "tacfind.viz.trace_video_pipeline"}

Colour = tuple[int, int, int]


def rgb(hex_colour: str) -> Colour:
    """'#rrggbb' -> (r, g, b)."""
    return tuple(int(hex_colour.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))


def mix(a: Colour, b: Colour, t: float) -> Colour:
    """sRGB mix of two colours, t clipped to [0, 1] (the page's `tracedraw.mix`)."""
    t = min(max(float(t), 0.0), 1.0)
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """DejaVu Sans (ships with matplotlib, so every machine has it; it holds the marks used here) at size px."""
    prop = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def name(s: str | None) -> str:
    """Object name for display ('tomato_soup_can' -> 'tomato soup can'; None -> 'nothing')."""
    return s.replace("_", " ") if s else "nothing"


def wrap(text: str, f: ImageFont.FreeTypeFont, width: float) -> list[str]:
    """Greedy word wrap of text to lines no wider than width px."""
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and f.getlength(trial) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + [cur] if cur else lines


def paragraph(d: ImageDraw.ImageDraw, x: float, y: float, text: str, size: int, fill: Colour, width: float,
              bold: bool = False, lead: float = 1.3) -> float:
    """Wrapped text at (x, y) (top left); returns the y below its last line."""
    f = font(size, bold)
    for line in wrap(text, f, width):
        d.text((x, y), line, font=f, fill=fill)
        y += round(size * lead)
    return y


def dashed(d: ImageDraw.ImageDraw, pts: list[tuple[float, float]], fill: Colour, width: int, dash: float = 7,
           gap: float = 4) -> None:
    """Dashed polyline (the dash pattern runs on along the whole line)."""
    on, left = True, dash
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        seg = float(np.hypot(x1 - x0, y1 - y0))
        pos = 0.0
        while pos < seg:
            step = min(left, seg - pos)
            a, b = pos / seg, (pos + step) / seg
            if on:
                d.line([(x0 + a * (x1 - x0), y0 + a * (y1 - y0)), (x0 + b * (x1 - x0), y0 + b * (y1 - y0))],
                       fill=fill, width=width)
            pos, left = pos + step, left - step
            if left <= 1e-9:
                on, left = not on, dash if not on else gap


def load_episode(folder: Path, key: str) -> dict | None:
    """One traced episode: its JSON with the int8 arrays decoded (`q`, their scales in `q_scale`) and its clip frames
    (None if not written)."""
    path = folder / f"{key}.json"
    if not path.is_file():
        return None
    ep = json.loads(path.read_text())
    ep["q_scale"] = {k: v["scale"] for k, v in ep["q"].items()}
    ep["q"] = {k: dequantize(v) for k, v in ep["q"].items()}
    ep["frames"] = [np.asarray(f)[..., :3] for f in imageio.mimread(folder / ep["clip"], memtest=False)]
    return ep


def clip_image(ep: dict, k: int, width: int) -> Image.Image:
    """Clip frame of step k scaled to width px (aspect kept)."""
    frame = Image.fromarray(ep["frames"][min(k, len(ep["frames"]) - 1)])
    return frame.resize((width, round(frame.height * width / frame.width)), Image.LANCZOS)


def title_card(size: tuple[int, int], bg: Colour, fg: Colour, muted: Colour, heading: str, lines: list[str],
               scale: float = 1.0) -> np.ndarray:
    """A plain card: the heading and a few lines, centred block, left-aligned text."""
    im = Image.new("RGB", size, bg)
    d, w = ImageDraw.Draw(im), size[0] * 0.7
    x, y = size[0] * 0.15, size[1] * 0.3
    y = paragraph(d, x, y, heading, round(44 * scale), fg, w, bold=True) + 16 * scale
    for line in lines:
        y = paragraph(d, x, y, line, round(24 * scale), muted, w) + 6 * scale
    return np.asarray(im)


def encode(frames: Iterator[np.ndarray], path: Path, fps: int, crf: int) -> int:
    """H.264 yuv420p mp4 with the index up front (faststart, for web and slides); returns the frame count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=None, macro_block_size=1, pixelformat="yuv420p",
                            ffmpeg_params=["-crf", str(crf), "-preset", "slow", "-movflags", "+faststart"]) as w:
        for f in frames:
            w.append_data(f)
            n += 1
    return n


def compose(folder: Path, out: Path, layout: str, ctx: dict) -> dict:
    """The video of one layout over the scenarios found in folder.

    Args:
        folder: trace directory (<scenario>.json / .mp4). out: mp4 path. layout: a key of `LAYOUTS`.
        ctx: what the layout needs beyond the episode (recognition: run, actor, scores).
    Returns:
        {"frames", "seconds", "scenarios": [letter, ...], "bytes"}.
    """
    lay = importlib.import_module(LAYOUTS[layout])
    eps = [(letter, ep) for key, letter in SCENARIOS if (ep := load_episode(folder, key)) is not None]
    if not eps:
        raise FileNotFoundError(f"no traced scenarios in {folder}")
    fps = eps[0][1]["fps"]

    def frames() -> Iterator[np.ndarray]:
        for letter, ep in eps:
            ep = lay.prepare(ep)
            card = lay.title(letter, ep, ctx)
            yield from (card for _ in range(round(TITLE_S * fps)))
            yield from (lay.frame(ep, letter, k, ctx) for k in range(ep["steps"]))

    n = encode(frames(), out, fps, lay.CRF)
    return {"frames": n, "seconds": n / fps, "scenarios": [letter for letter, _ in eps], "bytes": out.stat().st_size}
