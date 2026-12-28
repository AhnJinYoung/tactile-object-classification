"""Showcase block of a version's report in the Reports tab: the per-object outcome table, contact sheets, cluttered
scenes and per-object clips written by `scripts/evaluate.py --showcase` (`tacfind/viz/showcase.py`).

The material is copied into the report store, `runs/reports/<version>/showcase/` (git-ignored), by
    python -m tacfind.report.showcase <version> <showcase dir>       (or scripts/milestone.py --showcase <dir>)
and picked up by `tacfind.report.versions` whenever that folder exists. The clips of each gallery group (also
failures/<split>_<object>.mp4, failed attempts) are joined without re-encoding into one MP4 per group, and a tile plays
its time span of it (the published artifact holds at most 512 files); one WebP sprite of posters (middle frames,
ffmpeg) per group and WebP contact sheets are made at build time into `showcase/derived/`. Clips that cannot be read
or joined are published one by one.
"""

import argparse
import json
import shutil
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from tacfind.report.configs import REPO

STORE = REPO / "runs" / "reports"
SPLITS = {"train": "Training objects",
          "heldout": "Zero-shot objects (never seen in training; only their shape, a point cloud, is given)"}
FORCE_LIMIT = 50.0  # N: the hand's maximum load; the real pad sensor reads up to 30 N
SPRITE_WIDTH, SPRITE_COLS = 400, 8  # px per poster cell, cells per sprite row
PACK_WIDTH = 1440  # px, the joined clips


def import_showcase(src: Path, version: str, store: Path = STORE) -> Path:
    """Copy the showcase material (results_*.json, results.md, contact sheets, clips) into the version's store."""
    dest = store / version / "showcase"
    if dest.exists():
        shutil.rmtree(dest)
    keep = (".json", ".md", ".png", ".mp4")
    shutil.copytree(src, dest, ignore=lambda d, names: [n for n in names
                                                        if not (Path(d, n).is_dir() or Path(n).suffix in keep)])
    return dest


def duration(clip: Path) -> float | None:
    """Length of `clip` in s (None without ffmpeg or for an unreadable clip)."""
    if not shutil.which("ffprobe"):
        return None
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(clip)],
                           capture_output=True, text=True)
    try:
        return float(probe.stdout.strip())
    except ValueError:
        return None


def pack(clips: list[Path], out: Path) -> list[float] | None:
    """Join `clips` (one encoding: they come from one recorder) into `out`, `PACK_WIDTH` px wide: about half the size,
    the page may hold 256 MiB in all. Kept while newer than every clip and made the same way (`out`.json).

    Returns:
        Start times of the clips in `out` and its end, s (len(clips) + 1), or None when a clip cannot be read or
        ffmpeg fails (the clips are then published one by one).
    """
    meta, names = out.with_suffix(".json"), [c.name for c in clips]
    if out.is_file() and meta.is_file() and out.stat().st_mtime >= max(c.stat().st_mtime for c in clips):
        cached = json.loads(meta.read_text())
        if cached["clips"] == names and cached.get("width") == PACK_WIDTH:
            return cached["bounds"]
    lengths = [duration(c) for c in clips]
    if not shutil.which("ffmpeg") or None in lengths:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{c.resolve()}'\n" for c in clips))
    done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-vf",
                           f"scale='min(iw,{PACK_WIDTH})':-2", "-c:v", "libx264", "-crf", "33", "-g", "50", "-preset",
                           "slow", "-an", "-movflags", "+faststart", str(out)], capture_output=True)
    listing.unlink()
    if done.returncode != 0:
        return None
    bounds = [round(float(t), 3) for t in np.concatenate([[0.0], np.cumsum(lengths)])]
    meta.write_text(json.dumps({"clips": names, "width": PACK_WIDTH, "bounds": bounds}))
    return bounds


def middle_frame(clip: Path, width: int) -> Image.Image | None:
    """The middle frame of `clip` scaled to `width` px (None without ffmpeg or for an unreadable clip)."""
    length = duration(clip)
    if length is None or not shutil.which("ffmpeg"):
        return None
    mid = length / 2
    png = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{mid:.2f}", "-i", str(clip), "-frames:v", "1", "-vf",
                          f"scale={width}:-2", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
    return Image.open(BytesIO(png.stdout)).convert("RGB") if png.returncode == 0 and png.stdout else None


def sprite(clips: list[Path], out: Path, width: int = SPRITE_WIDTH, cols: int = SPRITE_COLS) -> dict | None:
    """One WebP grid of the clips' middle frames, row-major, one `width`-px cell per clip (one file instead of a
    poster per clip: the published artifact holds at most 512 files). Kept while newer than every clip and made
    from the same clip list and cell size (`out`.json).

    Returns:
        {"cols", "rows", "w", "h"} of the grid (cell size in px), or None when no frame could be made.
    """
    meta, names = out.with_suffix(".json"), [c.name for c in clips]
    if out.is_file() and meta.is_file() and out.stat().st_mtime >= max(c.stat().st_mtime for c in clips):
        grid = json.loads(meta.read_text())
        if grid.pop("clips") == names and grid["w"] == width and grid["cols"] == min(cols, len(clips)):
            return grid
    frames = [middle_frame(c, width) for c in clips]
    if not any(frames):
        return None
    h = max(f.height for f in frames if f)
    grid = {"cols": min(cols, len(clips)), "rows": -(-len(clips) // cols), "w": width, "h": h}
    sheet = Image.new("RGB", (grid["cols"] * width, grid["rows"] * h))
    for i, f in enumerate(frames):
        if f:
            sheet.paste(f, ((i % grid["cols"]) * width, (i // grid["cols"]) * h))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "WEBP", quality=72)
    meta.write_text(json.dumps(grid | {"clips": names}))
    return grid


def gallery_group(title: str, key: str, items: list[tuple[str, str, str]], folder: Path, prefix: str,
                  files: dict[str, Path]) -> dict | None:
    """A gallery group of clips with one sprite of posters and one joined clip (`pack`); `items` = [(clip path in
    `folder`, tile label, player caption)], missing clips skipped; adds the published files to `files`. A tile's
    `start` / `end` (s) give its span of the joined clip. None when no clip exists."""
    items = [i for i in items if i[0] and (folder / i[0]).is_file()]
    if not items:
        return None
    joined = folder / "derived" / f"pack_{key}.mp4"
    bounds = pack([folder / rel for rel, _, _ in items], joined) if len(items) > 1 else None
    if bounds:
        files[f"{prefix}/derived/{joined.name}"] = joined
        tiles = [{"clip": f"{prefix}/derived/{joined.name}", "start": a, "end": b, "label": label, "caption": cap}
                 for (_, label, cap), a, b in zip(items, bounds, bounds[1:])]
    else:
        files |= {f"{prefix}/{rel}": folder / rel for rel, _, _ in items}
        tiles = [{"clip": f"{prefix}/{rel}", "label": label, "caption": cap} for rel, label, cap in items]
    out = folder / "derived" / f"sprite_{key}.webp"
    grid = sprite([folder / rel for rel, _, _ in items], out)
    if grid:
        files[f"{prefix}/derived/{out.name}"] = out
    return {"title": title, "sprite": {"src": f"{prefix}/derived/{out.name}", **grid} if grid else None,
            "tiles": tiles}


def summary(objects: list[dict], label: str) -> list[str]:
    """The two summary lines: lift success per split with counts, and what the clips show."""
    parts = []
    for split, title in SPLITS.items():
        rows = [o for o in objects if o["split"] == split]
        if rows:
            ok, n = sum(o["successes"] for o in rows), sum(o["attempts"] for o in rows)
            parts.append(f"{title.split(' (')[0].lower()} {ok}/{n} ({100 * ok / n:.1f} %, {len(rows)} objects)")
    return [f"Lift success, {label}: " + "; ".join(parts) + ".",
            "Each clip shows a successful attempt where one exists, so the clips are not a fair sample: the table is "
            "the honest measure."]


def showcase_data(folder: Path, prefix: str) -> tuple[dict, dict[str, Path]] | None:
    """Page data of one showcase folder (None without results); clip and image paths are published under `prefix`
    (e.g. reports/v5/showcase).

    Returns:
        ({"summary", "forceLimit", "objects" (split order, worst first), "sheets", "reel" (path | None),
          "groups": [{"title", "sprite" ({"src", "cols", "rows", "w", "h"} | None), "tiles": [{"clip", "label",
          "caption"}]}] (cluttered scenes, training, zero-shot, failures)},
         {published path: source file}).
    """
    order = lambda p: (list(SPLITS) + [p.stem]).index(p.stem.removeprefix("results_"))  # noqa: E731 - train first
    results = [json.loads(p.read_text()) for p in sorted(folder.glob("results_*.json"), key=order)]
    if not results:
        return None
    files, derived = {}, folder / "derived"
    objects = [o for r in results for o in r["objects"]]
    rows = [{"object": o["object"], "split": o["split"], "successes": o["successes"], "attempts": o["attempts"],
             "time": o.get("median_time_to_lift_s"), "force": o.get("peak_pad_force_n"),
             "depth": o.get("max_penetration_mm"), "outcome": o.get("clip_outcome"), "clip": o.get("clip")}
            for o in sorted(objects, key=lambda o: (list(SPLITS).index(o["split"]) if o["split"] in SPLITS else 9,
                                                    o["successes"] / max(o["attempts"], 1), o["object"]))]
    sheets = []
    for split, title in SPLITS.items():
        png = folder / f"contact_sheet_{split}.png"
        if png.is_file():
            out = derived / f"contact_sheet_{split}.webp"
            if not out.is_file() or out.stat().st_mtime < png.stat().st_mtime:
                out.parent.mkdir(parents=True, exist_ok=True)
                Image.open(png).convert("RGB").save(out, "WEBP", quality=80)
            files[f"{prefix}/derived/{out.name}"] = out
            sheets.append({"src": f"{prefix}/derived/{out.name}", "title": title})
    split_name = lambda s: SPLITS.get(s, s).split(" (")[0].lower()  # noqa: E731
    name, lifts = (lambda o: o.replace("_", " ")), (lambda r: f"{r['successes']}/{r['attempts']}")  # noqa: E731
    clutter = [(f"clutter/clutter_{c['split']}_{c['scene']}.mp4", f"scene {c['scene']} ({split_name(c['split'])})",
                f"Cluttered scene {c['scene']} ({split_name(c['split'])}): {c['lifts']} lifts in "
                f"{c['episodes_finished']} finished episodes.") for r in results for c in r.get("clutter", [])]
    groups = [gallery_group("Cluttered scenes", "clutter", clutter, folder, prefix, files)]
    for split, title in SPLITS.items():
        items = [(r["clip"], f"{name(r['object'])} · {lifts(r)}", f"{name(r['object'])} ({split_name(split)}): "
                  f"{lifts(r)} lifts; this clip: {(r['outcome'] or 'n/a').lower()}.")
                 for r in sorted(rows, key=lambda r: r["object"]) if r["split"] == split]
        groups.append(gallery_group(title, split, items, folder, prefix, files))
    by_key = {f"{r['split']}_{r['object']}": r for r in rows}
    fails = [(f"failures/{p.name}", f"{name(by_key[p.stem]['object'])} · {lifts(by_key[p.stem])}",
              f"{name(by_key[p.stem]['object'])} ({split_name(by_key[p.stem]['split'])}): a failed attempt; "
              f"{lifts(by_key[p.stem])} lifts overall.")
             for p in sorted((folder / "failures").glob("*.mp4")) if p.stem in by_key]
    groups.append(gallery_group("Failures (failed attempts of weak objects)", "failures", fails, folder, prefix,
                                files))
    reel = folder / "reel.mp4"  # optional: every clip of the showcase joined into one video
    if reel.is_file():
        files[f"{prefix}/reel.mp4"] = reel
    return {"summary": summary(objects, results[0].get("label", "")), "forceLimit": FORCE_LIMIT,
            "objects": [{k: v for k, v in r.items() if k != "clip"} for r in rows], "sheets": sheets,
            "reel": f"{prefix}/reel.mp4" if reel.is_file() else None, "groups": [g for g in groups if g]}, files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Copy showcase material into the report store of a run version.")
    ap.add_argument("version", help="run version, e.g. v5")
    ap.add_argument("src", type=Path, help="output directory of scripts/evaluate.py --showcase")
    args = ap.parse_args()
    print(f"copied into {import_showcase(args.src, args.version)}; now run python scripts/report.py")
