"""Figures of a version's story block (`tacfind.report.story`) drawn from the run's own files: the learning curves
against a reference version on a shared step axis, the hand torque against its cap, and a contact sheet of rollout
video frames in their three views. Laptop side, CPU (matplotlib, ffmpeg for the frames); input: the metrics rows of
`runs/reports/<version>/metrics.jsonl` and the run's `videos/collector_<iter>.mp4`.
"""

import subprocess
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from tacfind.report.progress import STYLE, series, smooth  # noqa: E402
from tacfind.report.version_figs import save  # noqa: E402

BIG = STYLE | {"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 13,
               "ytick.labelsize": 13}  # report style, labels readable at page width
RUN, REF = "#f47230", "#257de0"  # the run (orange) and its reference (blue): page palette --s2 / --s1
PHASE = "#d9d9d9"  # shaded "avoids contact" phase
CURVES = (("rollout/success_rate", "success rate", 100, "% of episodes"),
          ("rollout/contact_frac", "time in contact", 100, "% of steps"),
          ("reward/lift", "lift reward", 1, "per step"),
          ("rollout/pad_force_over_30n", "pad force over 30 N", 100, "% of pad readings"))
VIEW_H = 360  # rollout videos: 1440 x 408 frames, three 480 x 360 views over a 48 px caption bar (cropped)


def smoothed(rows: list[dict], key: str, scale: float, w: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """(million steps, trailing mean over `w` logs x scale) of a metric."""
    x, y = series(rows, key)
    return x, (smooth(y, w)[0] * scale if len(y) else y)


def avoid_phase(rows: list[dict], low: float = 0.01, high: float = 0.05) -> tuple[float, float] | None:
    """(start, end) million steps of the no-contact phase: from the first log where the smoothed contact share falls
    below `low` to the next one where it exceeds `high` (None: no such phase)."""
    x, y = smoothed(rows, "rollout/contact_frac", 1.0, 5)
    below = np.nonzero(y < low)[0]
    above = np.nonzero((y > high) & (np.arange(len(y)) > below[0]))[0] if len(below) else []
    return (float(x[below[0]]), float(x[above[0]])) if len(above) else None


def curves_figure(run: list[dict], ref: list[dict], names: tuple[str, str], path: Path, x_max: float = 1000) -> None:
    """2 x 2 small multiples of `CURVES`, run (orange) and reference (blue) on one step axis up to `x_max` M; the
    run's line ends with a "stopped" mark, its no-contact phase (`avoid_phase`) is shaded."""
    phase, end = avoid_phase(run), run[-1]["step"] / 1e6
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
        for ax, (key, title, scale, unit) in zip(axes.flat, CURVES):
            if phase:
                ax.axvspan(*phase, color=PHASE, alpha=0.6, lw=0)
            for rows, name, color in ((ref, names[1], REF), (run, names[0], RUN)):
                x, y = smoothed(rows, key, scale)
                ax.plot(x, y, color=color, lw=2.6)
                if len(y):
                    ax.annotate(name, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", color=color,
                                fontsize=13, fontweight="bold", va="center")
            x, y = smoothed(run, key, scale)
            if len(y):
                ax.plot(x[-1], y[-1], marker="X", ms=13, color=RUN, mec="white")
            ax.set_title(title, loc="left")
            ax.set_ylabel(unit)
            ax.set_xlim(0, x_max * 1.12)
            ax.set_ylim(bottom=0)
        for ax in axes[1]:
            ax.set_xlabel("million env steps")
        if phase:
            for ax in axes.flat[:3]:
                ax.text(sum(phase) / 2, ax.get_ylim()[1] * 0.95, "v24a avoids\ncontact", ha="center", va="top",
                        fontsize=12, color="#4d4d4d")
        axes[0, 0].annotate(f"stopped by user\nat {end:.0f} M", (end, 1.5), xytext=(end, 22), ha="center",
                            fontsize=12, color=RUN, arrowprops={"arrowstyle": "->", "color": RUN})
        fig.tight_layout()
        save(fig, path)


def torque_figure(rows: list[dict], cap: float, path: Path) -> None:
    """Hand torque over training: the 99th percentile relative to the real limit with the cap line, and the share of
    actuator-steps held at the cap."""
    with plt.rc_context(BIG):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
        x, y = series(rows, "rollout/hand_torque_p99")
        a.plot(x, y, color=RUN, lw=1.2, alpha=0.9)
        a.axhline(cap, color="#262626", ls="--", lw=1.6)
        a.text(x[-1] if len(x) else 0, cap + 0.03, f"cap {cap:g} x real limit", ha="right", fontsize=13)
        a.set_ylim(0, 1.0)
        a.set_title("largest finger torques (99th percentile)", loc="left")
        a.set_ylabel("x real joint limit")
        x, y = smoothed(rows, "rollout/hand_torque_capped", 100, 5)
        b.plot(x, y, color=RUN, lw=2.4)
        b.set_title("finger motors held at the cap", loc="left")
        b.set_ylabel("% of motor-steps")
        b.set_ylim(bottom=0)
        for ax in (a, b):
            ax.set_xlabel("million env steps")
            ax.set_xlim(left=0)
        fig.tight_layout()
        save(fig, path)


def frame(video: Path, t: float, box: tuple | None = None) -> Image.Image:
    """The three views of `video` at `t` s (ffmpeg, CPU): the pixels `box` (left, top, right, bottom), by default the
    1440 x 360 views of a rollout video."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", str(video), "-frames:v", "1", "-f",
                          "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    img = Image.open(BytesIO(raw)).convert("RGB")
    return img.crop(box or (0, 0, img.width, VIEW_H))


def frames_figure(moments: list[tuple[Path, float, str]], path: Path, width: int = 1200,
                  box: tuple | None = None, views: tuple = ("overview", "side", "hand close-up")) -> None:
    """Contact sheet: one row per (video, time s, label), all camera `views`, the label in a left column; WebP.
    `box`: where the views are in the video (`frame`)."""
    label_w, font = 230, ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 22)
    rows = [frame(v, t, box) for v, t, _ in moments]
    scale = (width - label_w) / rows[0].width
    h = int(rows[0].height * scale)
    sheet = Image.new("RGB", (width, h * len(rows) + 40), "white")
    draw = ImageDraw.Draw(sheet)
    for i, ((_, _, label), img) in enumerate(zip(moments, rows)):
        sheet.paste(img.resize((width - label_w, h)), (label_w, 40 + i * h))
        draw.multiline_text((12, 40 + i * h + h // 2), label, fill="#262626", font=font, anchor="lm", spacing=6)
    for j, view in enumerate(views):
        draw.text((label_w + (j + 0.5) * (width - label_w) / len(views), 20), view, fill="#262626", font=font, anchor="mm")
    sheet.save(path, "WEBP", quality=80, method=4)
