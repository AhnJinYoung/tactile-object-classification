"""Failure-case tables of a version's story (tacfind/report/story.py): what each recorded training clip shows,
counted by type and training phase, and the resolved-config settings that differ from the reference run.

The per-clip labels come from watching the clips (`runs/reports/<v>/diag/labels.yaml`); the counts, phases,
object names and config values are read from files here.
"""

from pathlib import Path

import yaml

TYPES = {"stays_high": "Stays high: hand held far above the objects",
         "leaves_table": "Leaves the table: arm past the edge or below the table top",
         "near_no_touch": "Close, but no touch: hand among the objects, no pad contact",
         "touch_no_close": "Touches, does not close: pads on an object, fingers stay open",
         "lift_no_grasp": "Near miss: object rises on the fingers, no grasp",
         "untrained": "Random start (iteration 0)"}
# settings new in the reference's absence that change behaviour (all others are off or neutral, see the hand-back)
NEW_KEYS = ("env.hand_force_cap", "env.objects.packing", "env.objects.packing_gap", "env.objects.yaw_jitter",
            "env.objects.min_objects", "env.objects.inside_table", "env.randomize.ranges")
SKIP = ("name", "version", "description", "env.render.")


def failure_table(labels: Path, per_iter: int, names: list[str], split: float = 320e6) -> dict:
    """Clips per failure type and phase, with the objects the caption names as touched.

    Args:
        labels: yaml {iteration: {type, objects: [gso67 index, ...]}}.
        per_iter: env steps per training iteration.
        names: plain object names by gso67 index.
        split: env step where v24a starts to touch (start of the second phase).
    Returns:
        {"head", "rows"} table.
    """
    rows = yaml.safe_load(labels.read_text())
    out = []
    for key, label in TYPES.items():
        its = [i for i, r in rows.items() if r["type"] == key]
        if not its:
            continue
        early = sum(i * per_iter < split for i in its)
        objs = sorted({names[o] for i in its for o in rows[i].get("objects", [])})
        out.append([label, str(early), str(len(its) - early), ", ".join(objs) or "-"])
    early = sum(i * per_iter < split for i in rows)
    out.append(["All clips", str(early), str(len(rows) - early), ""])
    return {"head": ["What the clip shows", f"0-{split / 1e6:.0f} M: avoids contact",
                     f"{split / 1e6:.0f} M-end: touches", "Objects touched"], "rows": out}


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def config_diff(cfg: dict, ref: dict, names: tuple[str, str]) -> dict:
    """Resolved-config settings that differ between a run and its reference (render settings left out)."""
    a, b = flat(cfg), flat(ref)
    keys = [k for k in a if k in b and a[k] != b[k] and not k.startswith(SKIP)] + [k for k in NEW_KEYS if k in a]
    return {"head": ["Setting", *names], "rows": [[k, str(a[k]), str(b.get(k, "(absent)"))] for k in keys]}
