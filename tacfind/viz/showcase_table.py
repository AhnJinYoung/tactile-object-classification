"""Outcome table and contact sheet of the showcase (`tacfind/viz/showcase.py`): one row per object from its attempts'
results, the markdown table (worst objects first per split, with per-split totals) and the labelled image grid."""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


FAILURES = ("never touched", "touched, never clamped or carried", "carried without a clamp",
            "clamped, hold never started", "hold dropped", "timeout mid-hold", "other")


def failure_type(r: dict) -> str:
    """What went wrong in a failed attempt (Recorder result), the first matching of `FAILURES`."""
    if r["first_touch_s"] is None:
        return FAILURES[0]
    if not r["clamp_s"]:
        return FAILURES[1] if not r["carry_s"] else FAILURES[2]
    if not r["hold_s"]:
        return FAILURES[3]
    return FAILURES[4] if r["hold_drops"] else FAILURES[5] if r["timeout"] else FAILURES[6]


def _median(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def row(name: str, split: str, runs: list[dict], sampled: list[dict], env, clip: Path, out: Path, tag: str) -> dict:
    """Table row of one object from its mean-action attempts `runs` and sampled-action attempts `sampled` (Recorder
    results). Times in s, forces in N, depths and heights in mm / cm."""
    dt, ok = env.cfg.timestep * env.cfg.substeps, [r for r in runs if r["success"]]
    hold, strict = sum(r["hold_s"] for r in runs), sum(r["strict_hold_s"] for r in runs)
    return {"object": name, "split": split, "attempts": len(runs), "successes": len(ok),
            "successes_sampled": sum(r["success"] for r in sampled), "attempts_sampled": len(sampled),
            "median_time_to_first_touch_s": _median([r["first_touch_s"] for r in runs]),
            "touched_attempts": sum(r["first_touch_s"] is not None for r in runs),
            "median_time_to_lift_s": _median([r["steps"] * dt for r in ok]),  # to success (the hold completed)
            "peak_pad_force_n": max(r["peak_force"] for r in runs),
            "median_peak_pad_force_n": _median([r["peak_force"] for r in runs]),
            "max_penetration_mm": max(r["max_depth"] for r in runs) * 1e3,
            "strict_clamp_hold_share": strict / hold if hold else None,
            "hold_drops": sum(r["hold_drops"] for r in runs),
            "median_hold_height_cm": _median([r["hold_height"] * 100 for r in ok]),
            "max_hold_height_cm": max((r["hold_height"] for r in runs), default=0.0) * 100,
            "max_hold_travel_cm": max((r["hold_travel"] for r in runs), default=0.0) * 100,
            "pushed_off_attempts": sum(r["pushed_off"] > 0 for r in runs),
            "failure_types": {t: n for t in FAILURES if (n := sum(failure_type(r) == t for r in runs
                                                                  if not r["success"] and "clamp_s" in r))},
            "clip": str(clip.relative_to(out)), "clip_outcome": tag}


def table_md(rows: list[dict]) -> str:
    """Markdown table of the rows, worst objects first within each split, with per-split totals."""
    head = ["object", "split", "successes (mean action)", "successes (sampled)", "first touch s", "time to success s",
            "peak pad force N (max / median)", "deepest contact mm", "strict pad clamp share of hold", "drops in hold",
            "hold height cm (median / max)", "hold travel cm (max)", "pushed off table"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    for split in dict.fromkeys(r["split"] for r in rows):
        part = sorted((r for r in rows if r["split"] == split), key=lambda r: (r["successes"] / r["attempts"],
                                                                              r["object"]))
        for r in part:
            lines.append(f"| {r['object']} | {split} | {r['successes']}/{r['attempts']} | {r['successes_sampled']}/"
                         f"{r['attempts_sampled']} | {f(r.get('median_time_to_first_touch_s'))} | "
                         f"{f(r['median_time_to_lift_s'])} | {r['peak_pad_force_n']:.1f} / "
                         f"{r['median_peak_pad_force_n']:.1f} | {r['max_penetration_mm']:.1f} | "
                         f"{f(r.get('strict_clamp_hold_share'))} | {r.get('hold_drops', '-')} | "
                         f"{f(r.get('median_hold_height_cm'), 1)} / {f(r.get('max_hold_height_cm'), 1)} | "
                         f"{f(r.get('max_hold_travel_cm'), 1)} | {r.get('pushed_off_attempts', '-')} |")
        n, s = sum(r["attempts"] for r in part), sum(r["successes"] for r in part)
        ns, ss = sum(r["attempts_sampled"] for r in part), sum(r["successes_sampled"] for r in part)
        lines.append(f"| **all {split}** | {split} | {s}/{n} ({s / n:.1%}) | {ss}/{ns} ({ss / ns:.1%}) |"
                     + " |" * (len(head) - 4))
    return "\n".join(lines) + "\n" + failure_md(rows)


def failure_md(rows: list[dict]) -> str:
    """Markdown table: failed attempts per failure type and split (mean action)."""
    splits = list(dict.fromkeys(r["split"] for r in rows))
    count = lambda t, s: sum(r.get("failure_types", {}).get(t, 0) for r in rows if r["split"] == s)  # noqa: E731
    lines = ["", "| failure type | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    lines += [f"| {t} | " + " | ".join(str(count(t, s)) for s in splits) + " |" for t in FAILURES]
    return "\n".join(lines) + "\n"


def contact_sheet(tiles: list, path: Path, cols: int = 8, scale: float = 0.5) -> None:
    """Grid image of the view tiles (name, outcome, (H, W, 3)), each labelled."""
    h, w = (int(s * scale) for s in tiles[0][2].shape[:2])
    sheet = Image.new("RGB", (cols * w, math.ceil(len(tiles) / cols) * (h + 16)), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for k, (name, tag, img) in enumerate(tiles):
        x, y = k % cols * w, k // cols * (h + 16)
        sheet.paste(Image.fromarray(img).resize((w, h)), (x, y + 16))
        draw.text((x + 4, y + 2), f"{name}: {tag}", fill=(120, 230, 120) if tag == "SUCCESS" else (255, 120, 90))
    sheet.save(path)
