"""The TacSeek GSO dataset (67 objects chosen by the user, `tacfind/envs/gso67.yaml`) for the report's Objects tab:
checks the definition against the page's GSO objects and adds the look-alike pairs inside the set (aligned surface
distance and side gap from `gso_shapes.py`). `gso_section.py` puts the result into the page data as `gso.dataset`;
`docs/report/src/gso_set.js` draws the section "GSO dataset: 67 objects" from it and the objects' measured facts.
"""

from pathlib import Path

import numpy as np
import yaml

DEFINITION = Path(__file__).resolve().parents[1] / "envs" / "gso67.yaml"
FLAGS = {"soft": "soft in reality", "pieces": "several loose pieces scanned together",
         "package": "a retail box or pack, not the item", "mismatch": "the scan is not what the name says",
         "cord": "has a cable, cord or string", "moving": "has moving parts"}
NEAR = {"chamfer_mm": 4.0, "gap_mm": 12.0}  # look-alikes: surface distance and largest side difference under these


def load_dataset(path: Path = DEFINITION) -> list[dict]:
    """The definition's objects [{name, origin, label, flags, note}]; raises on a doubled name, an unknown flag or
    origin."""
    objects = yaml.safe_load(path.read_text())["objects"]
    names = [o["name"] for o in objects]
    if len(set(names)) != len(names):
        raise ValueError(f"objects listed twice in {path.name}")
    for o in objects:
        origin_ok = o["origin"] == "added by hand" or o["origin"].startswith("type pick: ")
        if set(o["flags"]) - set(FLAGS) or not origin_ok:
            raise ValueError(f"{o['name']}: unknown flag or origin")
    return objects


def near_pairs(names: list[str], shapes: Path) -> list[dict]:
    """Look-alike pairs among `names` (indices into it), closest first: [{a, b, chamfer_mm, gap_mm}]; [] without the
    shape file."""
    if not shapes.is_file():
        return []
    s = np.load(shapes)
    row = {n: names.index(n) for n in names}
    out = [{"a": row[str(s["names"][i])], "b": row[str(s["names"][j])], "chamfer_mm": round(float(c), 1),
            "gap_mm": round(float(g), 1)}
           for i, j, c, g in zip(s["i"], s["j"], s["chamfer_mm"], s["gap_mm"])
           if str(s["names"][i]) in row and str(s["names"][j]) in row and c < NEAR["chamfer_mm"] and g < NEAR["gap_mm"]]
    return sorted(out, key=lambda p: p["chamfer_mm"])


def dataset_section(objects: list[dict], shapes: Path, path: Path = DEFINITION) -> dict:
    """The page data of the dataset section.

    Args:
        objects: the page's GSO objects (catalogue rows). shapes: shapes.npz of `gso_shapes.py`. path: the definition.

    Returns:
        {source, flags {flag: text}, near {chamfer_mm, gap_mm}, rows: [definition entry + index (page object)],
        pairs: see `near_pairs` (indices into rows)}. Raises when a dataset object is not on the page.
    """
    entries, page = load_dataset(path), {o["name"]: k for k, o in enumerate(objects)}
    missing = [e["name"] for e in entries if e["name"] not in page]
    if missing:
        raise ValueError(f"dataset objects not in the GSO catalogue: {missing}")
    return {"source": f"{path.relative_to(path.parents[2])}: chosen by the user on 2026-12-08",
            "flags": FLAGS, "near": NEAR, "rows": [{**e, "index": page[e["name"]]} for e in entries],
            "pairs": near_pairs([e["name"] for e in entries], shapes)}
