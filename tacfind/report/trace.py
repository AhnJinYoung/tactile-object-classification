"""Trace block of a version's report ("How a touch becomes a confidence"): the episodes written by
`scripts/evaluate.py --trace` (`tacfind/viz/trace.py`), one clip and one JSON of per-step values each.

The material is copied into the report store, `runs/reports/<version>/trace/` (git-ignored), by
    python -m tacfind.report.trace <version> <trace dir>
and picked up by `tacfind.report.versions` whenever that folder exists. The page lists the scenarios from the small
index files (trace_<split>.json); each scenario's clip and JSON are published as they are and loaded only when shown.
"""

import argparse
import json
import shutil
from pathlib import Path

from tacfind.report.configs import REPO

STORE = REPO / "runs" / "reports"
SCENARIOS = (("train_target", "A", "the hand lifts the target"),
             ("train_distractor", "B", "the hand lifts a distractor"),
             ("heldout_target", "C", "held-out objects: the hand lifts the target"))  # page order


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
          "label"},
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
    return {"scenarios": out, "label": heads[out[0]["key"]].get("label", "")}, files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Copy trace material into the report store of a run version.")
    ap.add_argument("version", help="run version, e.g. v14")
    ap.add_argument("src", type=Path, help="output directory of scripts/evaluate.py --trace")
    args = ap.parse_args()
    print(f"copied into {import_trace(args.src, args.version)}; now run python scripts/report.py")
