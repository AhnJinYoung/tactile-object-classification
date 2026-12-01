"""Showcase block of a version's report in the Reports tab: the per-object outcome table, contact sheets, cluttered
scenes and per-object clips written by `scripts/evaluate.py --showcase` (`tacfind/viz/showcase.py`).

The material is copied into the report store, `runs/reports/<version>/showcase/` (git-ignored), by
    python -m tacfind.report.showcase <version> <showcase dir>       (or scripts/milestone.py --showcase <dir>)
and picked up by `tacfind.report.versions` whenever that folder exists. Clips are published as they are; a small WebP
poster per clip (its middle frame, ffmpeg) and WebP contact sheets are made at build time into `showcase/derived/`.
"""

import argparse
import json
import shutil
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image

from tacfind.report.configs import REPO

STORE = REPO / "runs" / "reports"
SPLITS = {"train": "Training objects", "heldout": "Held-out objects (never seen in training)"}
FORCE_LIMIT = 50.0  # N: the hand's maximum load; the real pad sensor reads up to 30 N
POSTER_WIDTH = 480  # px


def import_showcase(src: Path, version: str, store: Path = STORE) -> Path:
    """Copy the showcase material (results_*.json, results.md, contact sheets, clips) into the version's store."""
    dest = store / version / "showcase"
    if dest.exists():
        shutil.rmtree(dest)
    keep = (".json", ".md", ".png", ".mp4")
    shutil.copytree(src, dest, ignore=lambda d, names: [n for n in names
                                                        if not (Path(d, n).is_dir() or Path(n).suffix in keep)])
    return dest


def frame(clip: Path, out: Path, width: int = POSTER_WIDTH) -> Path | None:
    """WebP poster of `clip`: its middle frame scaled to `width` (kept when newer than the clip; None without
    ffmpeg)."""
    if out.is_file() and out.stat().st_mtime >= clip.stat().st_mtime:
        return out
    if not shutil.which("ffmpeg"):
        return None
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(clip)],
                           capture_output=True, text=True)
    mid = float(probe.stdout.strip() or 0) / 2
    png = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{mid:.2f}", "-i", str(clip), "-frames:v", "1", "-vf",
                          f"scale={width}:-2", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
    if png.returncode or not png.stdout:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.open(BytesIO(png.stdout)).convert("RGB").save(out, "WEBP", quality=75)
    return out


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
        ({"summary", "forceLimit", "objects" (split order, worst first), "groups", "sheets", "clutter"},
         {published path: source file}).
    """
    order = lambda p: (list(SPLITS) + [p.stem]).index(p.stem.removeprefix("results_"))  # noqa: E731 - train first
    results = [json.loads(p.read_text()) for p in sorted(folder.glob("results_*.json"), key=order)]
    if not results:
        return None
    files, derived = {}, folder / "derived"

    def clip(rel: str | None) -> dict:
        source = folder / (rel or "-")
        if not rel or not source.is_file():
            return {}
        files[f"{prefix}/{rel}"] = source
        poster = frame(source, derived / Path(rel).with_suffix(".webp"))
        if poster:
            files[f"{prefix}/derived/{Path(rel).with_suffix('.webp')}"] = poster
        return {"clip": f"{prefix}/{rel}", "poster": f"{prefix}/derived/{Path(rel).with_suffix('.webp')}" if poster
                else None}

    objects = [o for r in results for o in r["objects"]]
    rows = []
    for o in sorted(objects, key=lambda o: (list(SPLITS).index(o["split"]) if o["split"] in SPLITS else 9,
                                            o["successes"] / max(o["attempts"], 1), o["object"])):
        rows.append({"object": o["object"], "split": o["split"], "successes": o["successes"],
                     "attempts": o["attempts"], "time": o.get("median_time_to_lift_s"),
                     "force": o.get("peak_pad_force_n"), "depth": o.get("max_penetration_mm"),
                     "outcome": o.get("clip_outcome"), **clip(o.get("clip", ""))})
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
    clutter = [{"title": f"Cluttered scene {c['scene']} ({SPLITS.get(c['split'], c['split']).split(' (')[0].lower()}): {c['lifts']} lifts in "
                         f"{c['episodes_finished']} finished episodes",
                **clip(f"clutter/clutter_{c['split']}_{c['scene']}.mp4")}
               for r in results for c in r.get("clutter", [])]
    groups = [{"title": t, "objects": sorted((r for r in rows if r["split"] == s and r.get("clip")),
                                             key=lambda r: r["object"])} for s, t in SPLITS.items()]
    return {"summary": summary(objects, results[0].get("label", "")), "forceLimit": FORCE_LIMIT, "objects": rows,
            "groups": [g for g in groups if g["objects"]], "sheets": sheets,
            "clutter": [c for c in clutter if c.get("clip")]}, files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Copy showcase material into the report store of a run version.")
    ap.add_argument("version", help="run version, e.g. v5")
    ap.add_argument("src", type=Path, help="output directory of scripts/evaluate.py --showcase")
    args = ap.parse_args()
    print(f"copied into {import_showcase(args.src, args.version)}; now run python scripts/report.py")
