"""Object types of the Google Scanned Objects for the report's Objects tab: our label of what each object is (shoe,
bottle, plant pot, ...) from the committed `docs/report/gso_types.yaml` (labelled by an AI model, not dataset
metadata), and one dataset object per type. `gso_section.py` adds the result to the page data;
`docs/report/src/gso_groups.js` draws it, `gso.js` shows the type in the GSO table. The user's corrections made on the
page are written into the types file by `gso_type_edits.py` (moves, new types, and the optional `picks` and `dropped`
sections: a chosen dataset object per type, overruling the rule below, and types with no object in the dataset).

The pick of a type (a proposal for the user to review): among its members with a mesh, keep those that fit our hand
by size if any, then those not soft in reality if any, then those with a closed mesh if any; of these, the one whose
shape is most typical of the whole type (smallest summed aligned surface distance to the other members, from
`gso_shapes.py`; a pair that was not compared, or is farther than `CAP_MM`, counts as `CAP_MM`).
"""

from pathlib import Path

import numpy as np
import yaml

from tacfind.report.gso_groups import pair_matrix

TYPES_FILE = Path(__file__).resolve().parents[2] / "docs" / "report" / "gso_types.yaml"
CAP_MM = 50.0  # distance of two members never compared (their sizes differ by more than this on some side)
RULE = ("Among the type's objects that fit our hand by size (if any), then those not soft in reality (if any), then "
        "those with a closed mesh (if any): the one whose shape is most typical of the type (smallest summed surface "
        f"distance to the type's other objects; objects never compared count as {CAP_MM:g} mm apart).")


def load_types(path: Path = TYPES_FILE) -> tuple[dict[str, str], dict[str, dict]]:
    """({object name: type}, {type: {family, soft}}) of the types file; raises on an unknown or doubly listed type."""
    data = yaml.safe_load(path.read_text())
    types: dict[str, dict] = {}
    for family, members in data["families"].items():
        for t, info in members.items():
            if t in types:
                raise ValueError(f"type {t!r} is listed under two families")
            types[t] = {"family": family, "soft": bool(info["soft"])}
    unknown = {t for t in data["objects"].values() if t not in types}
    if unknown:
        raise ValueError(f"objects with types not listed under a family: {sorted(unknown)}")
    return data["objects"], types


def load_choices(path: Path = TYPES_FILE) -> tuple[dict[str, str], list[str]]:
    """({type: object name} chosen by the user, [type] dropped from the dataset) of the types file (both optional)."""
    data = yaml.safe_load(path.read_text())
    return dict(data.get("picks") or {}), list(data.get("dropped") or [])


def fits_size(size_mm: list[float] | None, limits: dict) -> bool:
    """True when the scan's sides lie within the hand guide's longest / shortest side (mass and softness ignored)."""
    return bool(size_mm) and max(size_mm) <= 1000 * limits["longest_m"] and min(size_mm) >= 1000 * limits["shortest_m"]


def pick(members: list[int], objects: list[dict], dist: np.ndarray, row: dict[int, int]) -> int:
    """Page index of the proposed dataset object of one type (see the module docstring).

    Args:
        members: page indices of the type's objects. objects: page objects with fits_size, soft_real, watertight.
        dist: (n, n) aligned Chamfer, mm (inf where not compared) over the shape file's objects; row: page index ->
            row of `dist` (objects without a mesh are missing).
    """
    pool = [k for k in members if k in row] or members
    for keep in (lambda o: o["fits_size"], lambda o: not o["soft_real"], lambda o: o.get("watertight")):
        pool = [k for k in pool if keep(objects[k])] or pool
    measured = [row[k] for k in members if k in row]
    if not measured or pool[0] not in row:
        return pool[0]
    cost = [np.minimum(dist[row[k], measured], CAP_MM).sum() for k in pool]
    return pool[int(np.argmin(cost))]


def type_section(objects: list[dict], limits: dict, shapes: Path, path: Path = TYPES_FILE) -> dict:
    """Adds type, family, fits_size and soft_real (our reading: the dataset category's or the type's softness, or
    null) to every page object (in place) and returns {source, rule, families: {family: [type]}, soft: [type],
    picks: {type: page index}, chosen: [type picked by the user, not the rule], dropped: [type]}. An object missing
    from the types file raises."""
    labels, types = load_types(path)
    chosen, dropped = load_choices(path)
    missing = [o["name"] for o in objects if o["name"] not in labels]
    if missing:
        raise ValueError(f"{len(missing)} objects have no type in {path.name}: {missing[:5]}")
    for o in objects:
        t = labels[o["name"]]
        o.update(type=t, family=types[t]["family"], fits_size=fits_size(o.get("size_mm"), limits),
                 soft_real=o.get("soft") or (t if types[t]["soft"] else None))
    row, dist = {}, np.zeros((0, 0))
    if shapes.is_file():
        s = np.load(shapes)
        page = {o["name"]: k for k, o in enumerate(objects)}
        row = {page[n]: r for r, n in enumerate(s["names"])}
        dist = pair_matrix(len(s["names"]), s["i"], s["j"], s["chamfer_mm"])
    families: dict[str, list[str]] = {}
    for t, info in types.items():
        families.setdefault(info["family"], []).append(t)
    by_type: dict[str, list[int]] = {}
    for k, o in enumerate(objects):
        by_type.setdefault(o["type"], []).append(k)
    page = {o["name"]: k for k, o in enumerate(objects)}
    chosen = {t: page[n] for t, n in chosen.items() if t in by_type and page.get(n) in by_type[t]}
    return {"source": "AI-labelled from name, description and picture, 2026-12-08 (docs/report/gso_types.yaml)",
            "rule": RULE, "families": families, "soft": [t for t, i in types.items() if i["soft"]],
            "picks": {t: chosen.get(t, pick(m, objects, dist, row)) for t, m in by_type.items()},
            "chosen": sorted(chosen), "dropped": [t for t in dropped if t in types]}
