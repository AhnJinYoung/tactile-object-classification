"""Trace block of a version's report ("How a touch becomes a confidence"): the episodes written by
`scripts/evaluate.py --trace` (`tacfind/viz/trace.py`), one clip and one JSON of per-step values each.

The material is copied into the report store, `runs/reports/<version>/trace/` (git-ignored), by
    python -m tacfind.report.trace <version> <trace dir>
and picked up by `tacfind.report.versions` whenever that folder exists. The page lists the scenarios from the small
index files (trace_<split>.json); each scenario's clip and JSON are published as they are and loaded only when shown.
`--video recognition` also composes the explainer "How recognition is scored" (`tacfind/viz/trace_video.py`) into
the store as recognition.mp4, shown above the block; `--video pipeline --out <mp4>` the block as a 16:9 video for
slides (not published):
    python -m tacfind.report.trace v14 runs/dev/v14/trace --video recognition
    python -m tacfind.report.trace v14 --video pipeline --out runs/dev/v14/trace/pipeline_slides.mp4
"""

import argparse
import json
import shutil
from pathlib import Path

from tacfind.report.configs import REPO

STORE = REPO / "runs" / "reports"
VIDEO = "recognition.mp4"  # the recognition explainer in the store's trace folder
SCENARIOS = (("train_target", "A", "the hand lifts the target"),
             ("train_distractor", "B", "the hand lifts a distractor"),
             ("heldout_target", "C", "zero-shot objects: the hand lifts the target"))  # page order


def import_trace(src: Path, version: str, store: Path = STORE) -> Path:
    """Copy the trace files (trace_*.json, <scenario>.json / .mp4) into the version's store."""
    dest = store / version / "trace"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in src.iterdir():
        if f.suffix in (".json", ".mp4"):
            shutil.copy2(f, dest / f.name)
    return dest


def trace_data(folder: Path, prefix: str) -> tuple[dict, dict[str, Path]] | None:
    """Page data of one trace folder (None without scenarios); files are published under `prefix`.

    Returns:
        ({"scenarios": [{"key", "letter", "title", "clip", "data", "objects", "target", "lifted", "steps", "dt",
                         "first_contact_s", "selection" {"n", "median", "q25", "q75"}, "scan" {"worlds", "lifts"}}],
          "label", "video" (published path of the recognition explainer, only if composed)},
         {published path: source file}).
    """
    heads = {}
    for index in sorted(folder.glob("trace_*.json")):
        scan = json.loads(index.read_text())
        for h in scan["episodes"]:
            heads[h["key"]] = h | {"scan": {"worlds": scan["worlds"], "lifts": scan["lifts"]}}
    out, files = [], {}
    for key, letter, title in SCENARIOS:
        h = heads.get(key)
        if h is None or not (folder / h["clip"]).is_file() or not (folder / h["data"]).is_file():
            continue
        out.append({k: h[k] for k in ("key", "objects", "target", "lifted", "steps", "dt", "first_contact_s",
                                      "selection", "scan", "views")}
                   | {"letter": letter, "title": title, "clip": f"{prefix}/{h['clip']}", "data": f"{prefix}/{h['data']}"})
        files |= {out[-1]["clip"]: folder / h["clip"], out[-1]["data"]: folder / h["data"]}
    if not out:
        return None
    data = {"scenarios": out, "label": heads[out[0]["key"]].get("label", "")}
    if (folder / VIDEO).is_file():
        data["video"] = f"{prefix}/{VIDEO}"
        files[data["video"]] = folder / VIDEO
    return data, files


def video_context(version: str, store: Path = STORE) -> dict:
    """What the recognition video states beyond the episodes, from the version's fetched run files: the version, the
    frozen actor (run name of the checkpoint the run started from) and the run's latest recognition scores."""
    from tacfind.report.perception_figs import perception_summary
    from tacfind.report.versions import read_run
    run = read_run(store / version)
    if run is None:
        raise FileNotFoundError(f"no fetched run files in {store / version}")
    init = run["cfg"].get("init_from")  # runs/<stamp>_<name>/ckpt/<ckpt>.pt
    return {"run": version, "actor": Path(init).parts[-3].split("_", 1)[-1] if init else "unknown",
            "scores": perception_summary(run["rows"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Copy trace material into the report store of a run version.")
    ap.add_argument("version", help="run version, e.g. v14")
    ap.add_argument("src", type=Path, nargs="?", help="output directory of scripts/evaluate.py --trace (omit to "
                    "use what the store holds)")
    ap.add_argument("--video", choices=["recognition", "pipeline"], help="compose this explainer video")
    ap.add_argument("--out", type=Path, help="video path (default: recognition.mp4 in the store's trace folder)")
    args = ap.parse_args()
    folder = STORE / args.version / "trace"
    if args.src:
        print(f"copied into {import_trace(args.src, args.version)}")
    if args.video:
        from tacfind.viz.trace_video import compose
        out = args.out or folder / (VIDEO if args.video == "recognition" else "pipeline.mp4")
        ctx = video_context(args.version) if args.video == "recognition" else {}
        print(f"{out}: {compose(folder, out, args.video, ctx)}")
    print("now run python scripts/report.py")
