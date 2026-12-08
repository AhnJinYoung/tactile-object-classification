"""Sprite sheets of the Objects tab images (`tacfind.report.page.object_gallery`): one WebP grid per view instead of
an inlined data URI or a side file per image. The published artifact holds at most 512 files, and a page that inlines
hundreds of data URIs cannot be shared outside the organization. The page shows a cell by CSS background position
(`docs/report/src/gallery.js`, the idiom of the showcase poster sprites).
"""

import json
from pathlib import Path

from PIL import Image

COLS = 8  # cells per sprite row


def sheet(images: list[Path], out: Path, quality: int, cols: int = COLS, cell: tuple[int, int] | None = None) -> dict:
    """One WebP grid of `images`, row-major, every cell of size `cell` (w, h px; default: the first image's size;
    other sizes are resized to it).
    Kept while newer than every image and made from the same image list (`out`.json).

    Args:
        images: Image files, in cell order (non-empty).
        out: The sprite file to write.
        quality: WebP quality of the sprite.
        cols: Cells per row (fewer when there are fewer images).
        cell: Cell size (w, h) in px, or None for the first image's size.

    Returns:
        {"cols", "rows", "w", "h"} of the grid (cell size in px); the sheet is exactly cols * w by rows * h px.
    """
    meta, names = out.with_suffix(".json"), [p.name for p in images]
    if out.is_file() and meta.is_file() and out.stat().st_mtime >= max(p.stat().st_mtime for p in images):
        grid = json.loads(meta.read_text())
        same = grid.pop("images") == names and grid.pop("quality") == quality and grid["cols"] == min(cols, len(images))
        if same and (cell is None or (grid["w"], grid["h"]) == tuple(cell)):
            return grid
    w, h = cell or Image.open(images[0]).size
    grid = {"cols": min(cols, len(images)), "rows": -(-len(images) // cols), "w": w, "h": h}
    canvas = Image.new("RGB", (grid["cols"] * grid["w"], grid["rows"] * grid["h"]))
    for i, path in enumerate(images):
        img = Image.open(path).convert("RGB")
        if img.size != (grid["w"], grid["h"]):
            img = img.resize((grid["w"], grid["h"]), Image.LANCZOS)
        canvas.paste(img, ((i % grid["cols"]) * grid["w"], (i // grid["cols"]) * grid["h"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, "WEBP", quality=quality, method=6)
    meta.write_text(json.dumps(grid | {"images": names, "quality": quality}))
    return grid
