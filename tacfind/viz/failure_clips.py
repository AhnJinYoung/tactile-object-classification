"""Clips of the failure cases of a target-finding run (`scripts/evaluate.py --failure-clips <dir>`): replays the
evaluation's mean-action rollouts (same seed, worlds and order as `find_eval.py`) and films the episodes chosen by
`tacfind/report/failures.py` (`<dir>/clip_select_<split>.json`) with the evaluation's clip renderer and live panels
(`find_clips.py`). An episode is accepted only when its replayed outcome, target and length match the failure records.
Writes `<dir>/clips/*.mp4` and `<dir>/clips_<split>.json`; a clip larger than `MAX_BYTES` is re-encoded smaller.
"""

import json
import subprocess
from pathlib import Path

import imageio_ffmpeg

from tacfind.train.find_eval import _build, play
from tacfind.viz.find_clips import CRF, ClipWriter, film

MAX_BYTES = 680_000  # per clip, for the report page


def shrink(path: Path, crf: int = CRF) -> None:
    """Re-encode `path` with a higher CRF (and, from CRF 40 on, at 0.75 scale) until it fits `MAX_BYTES`."""
    while path.stat().st_size > MAX_BYTES and crf < 46:
        crf += 3
        tmp = path.with_suffix(".tmp.mp4")
        scale = ["-vf", "scale=iw*3/4:-2"] if crf >= 40 else []
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path), *scale,
                        "-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(tmp)], check=True)
        tmp.replace(path)


def failure_clips(cfg, out: Path, split: str, label: str, seed: int = 0) -> list[dict]:
    """Film the chosen episodes of one split; returns the clip entries (with "class" and "reproduced")."""
    sel = json.loads((out / f"clip_select_{split}.json").read_text())
    tr, names = _build(cfg, split)
    writer, shown = ClipWriter(tr, names, label, split), []
    keep = 1 + max(c["episode"] for c in sel["clips"])
    absent_clips = any(c["condition"] == "absent" for c in sel["clips"])
    for absent in (False, True)[:1 + absent_clips]:
        # the absent rollout starts from the state the present one left: replay that one in full first
        rec = play(tr, False, absent, sel["episodes"] if absent_clips and not absent else keep, seed, tr.N, keep)
        ep, _ = rec.records()
        for c in (c for c in sel["clips"] if (c["condition"] == "absent") == absent):
            rows = [r for r in range(len(ep["world"])) if ep["world"][r] == c["world"] and ep["ep"][r] == c["episode"]]
            r = rows[0]
            same = (int(ep["outcome"][r]), int(ep["target"][r])) == (c["outcome"], c["target"]) and abs(
                float(ep["t_end"][r]) - c["t_end"]) < 0.01
            meta = film(writer, rec, r, ep, out, c["file"], c["why"])
            if meta:
                shrink(out / c["file"])
                shown.append(meta | {"class": c["class"], "reproduced": same,
                                     "bytes": (out / c["file"]).stat().st_size})
        del rec
    writer.close()
    tr.close()
    (out / f"clips_{split}.json").write_text(json.dumps(shown, indent=1, default=str))
    return shown
