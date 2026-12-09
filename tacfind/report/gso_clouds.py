"""Point-cloud pictures of the GSO dataset objects for the report (`tacfind.report.gso_physics`): every cloud of the
asset build (`tacfind.assets.build`) drawn as points, not as a mesh, from the gallery's three directions
(three-quarter, side, top; orthographic) in three colourings: true colour, part, and rigidity on one fixed scale for
all objects. One sprite sheet per colouring, one cell (the three views side by side) per object.

    python -m tacfind.report.gso_clouds <asset dir>     # writes <asset dir>/sprites/cloud_<colouring>.webp (+ .json)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image, ImageDraw

from tacfind.assets.mjcf import PALETTE
from tacfind.report.sprites import sheet

VIEW = (240, 200)                  # px per view; a cell holds the three views side by side
COLOURINGS = ("colour", "part", "rigidity")
RIGIDITY_MAP = "viridis"           # 0 (soft) .. 1 (rigid), the same for every object
SUPER = 2                          # supersampling factor
RADIUS = (1.4, 2.2, 7.0)           # point radius: x the mean point spacing, clipped to [lo, hi] final px
COLS, QUALITY = 4, 72              # cells per sprite row, WebP quality
LIGHT = np.array([0.4, -0.5, 0.75]) / np.linalg.norm([0.4, -0.5, 0.75])


def view_axes() -> dict[str, np.ndarray]:
    """{view: (3, 3) rows = image right, image up, towards the camera} in the mesh frame (z up), as the gallery."""
    az, el = np.radians(-50.0), np.radians(30.0)
    back = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    return {"threequarter": np.stack([right, np.cross(back, right), back]),
            "side": np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),
            "top": np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]])}


def spacing(xyz: np.ndarray) -> float:
    """Mean nearest-neighbour distance of the points (their units)."""
    p = torch.as_tensor(xyz, dtype=torch.float32)
    return float(torch.cdist(p, p).topk(2, largest=False).values[:, 1].mean())


def draw(xyz: np.ndarray, normal: np.ndarray, rgb: np.ndarray, axes: np.ndarray, gap: float) -> Image.Image:
    """One orthographic view: discs painted far to near, lit by |n . light|, with a thin darker rim; the disc radius
    follows the point spacing `gap` (m) so the surface reads as closed without hiding the points."""
    w, h = VIEW[0] * SUPER, VIEW[1] * SUPER
    p = (xyz - xyz.mean(0)) @ axes.T
    scale = 0.86 * min(w / max(np.ptp(p[:, 0]), 1e-6), h / max(np.ptp(p[:, 1]), 1e-6))
    mid = (p.max(0) + p.min(0)) / 2
    u = (p[:, 0] - mid[0]) * scale + w / 2
    v = h / 2 - (p[:, 1] - mid[1]) * scale
    shade = 0.62 + 0.38 * np.abs(normal @ LIGHT)
    col = np.clip(rgb * shade[:, None], 0, 255).astype(int)
    img = Image.new("RGB", (w, h), (246, 246, 242))
    pen, r = ImageDraw.Draw(img), SUPER * float(np.clip(RADIUS[0] * gap * scale / SUPER, *RADIUS[1:]))
    for i in np.argsort(p[:, 2]):
        c = tuple(col[i])
        pen.ellipse([u[i] - r, v[i] - r, u[i] + r, v[i] + r], fill=c, outline=tuple(int(0.7 * x) for x in c))
    return img.resize(VIEW, Image.LANCZOS)


def colours(cloud: dict, how: str) -> np.ndarray:
    """(n, 3) 0-255 point colours of one colouring."""
    if how == "colour":
        return cloud["rgb"].astype(float)
    if how == "part":
        return 255 * np.asarray(PALETTE, float)[cloud["part"] % len(PALETTE)]
    return 255 * colormaps[RIGIDITY_MAP](cloud["rigidity"])[:, :3]


def render_cells(cloud_file: Path, out: Path) -> list[Path]:
    """The three cells (one per colouring) of one object, saved as `<out>/<name>_<colouring>.png`."""
    cloud = dict(np.load(cloud_file))
    gap, files = spacing(cloud["xyz"]), []
    for how in COLOURINGS:
        cell = Image.new("RGB", (3 * VIEW[0], VIEW[1]))
        for k, axes in enumerate(view_axes().values()):
            cell.paste(draw(cloud["xyz"], cloud["normal"], colours(cloud, how), axes, gap), (k * VIEW[0], 0))
        files.append(out / f"{cloud_file.parent.name}_{how}.png")
        cell.save(files[-1])
    return files


def render_all(assets: Path) -> dict:
    """Cells of every object in `summary.json` order, packed into one sheet per colouring; returns
    {colouring: grid of `sprites.sheet`} (also written next to the sheets)."""
    names = [e["name"] for e in json.loads((assets / "summary.json").read_text()) if "error" not in e]
    cells = assets / "cells"
    cells.mkdir(exist_ok=True)
    for n in names:
        render_cells(assets / n / "cloud.npz", cells)
    return {how: sheet([cells / f"{n}_{how}.png" for n in names], assets / "sprites" / f"cloud_{how}.webp", QUALITY,
                       COLS) for how in COLOURINGS}


if __name__ == "__main__":
    print(render_all(Path(sys.argv[1])))
