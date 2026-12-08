"""Google Scanned Objects section of the Objects tab: reads the catalogue (`tacfind.report.gso_catalogue`) and the
renders (`tacfind.report.gso_render`) brought back into `runs/dev/gso/`, and packs the pictures into a few sprite
sheets per view (`CHUNK` objects each: the published artifact holds at most 512 files), and adds the shape groups
(`gso_groups.py`, from `shapes.npz` of `gso_shapes.py`), our object types (`gso_types.py`) and the chosen GSO dataset
(`gso_dataset.py`). `tacfind.report.page` inlines the result; `docs/report/src/gso.js` draws the table,
`gso_groups.js` the types and shape groups, `gso_set.js` the dataset.
"""

import json
from pathlib import Path

from tacfind.report.gso_dataset import DEFINITION, dataset_section
from tacfind.report.gso_groups import shape_groups
from tacfind.report.gso_types import TYPES_FILE, type_section
from tacfind.report.sprites import sheet

FOLDER = "gso"                     # runs/dev/gso/ (cache) and the published folder of the sprites
VIEWS = ("threequarter", "side", "hand")
CHUNK, COLS = 200, 10              # objects per sprite sheet, cells per sheet row
# per view: (cell w, h px; WebP quality), downsized from the 320 x 240 renders to keep the page near 13 MB of sprites
CELL = {"threequarter": ((280, 210), 50), "side": ((240, 180), 45), "hand": ((280, 210), 45)}
KEEP = ("name", "description", "category", "brand", "mass_g", "in_port", "size_mm", "volume_cm3", "faces",
        "watertight", "collision_pieces", "density_g_cm3", "soft", "fits", "fit_reasons", "sdf_inertial")


def gso_section(cache: Path, types: Path = TYPES_FILE, dataset: Path | None = DEFINITION) -> dict | None:
    """The page data of the GSO section; None when `cache`/gso.json is missing. `types`: the object types file;
    `dataset`: the chosen GSO dataset (None: left out).

    Returns:
        {sources, limits, soft_categories, annotation_keys: {key: objects with it}, chunk, views,
        sprites: {view: [{src, cols, rows, w, h}, ...] one per `CHUNK` objects}, objects: [catalogue row (`KEEP`
        fields) + image (index into every view's sprite cells, sheet = image // chunk) or null + the fields of
        `gso_types.type_section`], groups (see `gso_groups.shape_groups`; null without shapes.npz), types (see
        `gso_types.type_section`), dataset (see `gso_dataset.dataset_section`; null when left out)}.
    """
    if not (cache / "gso.json").is_file():
        return None
    cat = json.loads((cache / "gso.json").read_text())
    rendered = [o["name"] for o in cat["objects"]
                if all((cache / f"{o['name']}_{v}.webp").is_file() for v in VIEWS)]
    index = {n: i for i, n in enumerate(rendered)}
    keys: dict[str, int] = {}
    for o in cat["objects"]:
        for k in o.get("annotation_keys", []):
            keys[k] = keys.get(k, 0) + 1
    sprites = {}
    for v in VIEWS:
        sprites[v] = []
        for k in range(0, len(rendered), CHUNK):
            files = [cache / f"{n}_{v}.webp" for n in rendered[k:k + CHUNK]]
            name = f"{v}_{k // CHUNK}.webp"
            grid = sheet(files, cache / "sprites" / name, CELL[v][1], COLS, CELL[v][0])
            sprites[v].append({"src": f"{FOLDER}/{name}", **grid})
    objects = [{**{k: o.get(k) for k in KEEP}, "image": index.get(o["name"])} for o in cat["objects"]]
    types = type_section(objects, cat["limits"], cache / "shapes.npz", types)
    return {**{k: cat[k] for k in ("sources", "limits", "soft_categories")}, "annotation_keys": keys,
            "chunk": CHUNK, "views": list(VIEWS), "sprites": sprites, "objects": objects,
            "groups": shape_groups(cache / "shapes.npz", [o["name"] for o in objects]), "types": types,
            "dataset": dataset and dataset_section(objects, cache / "shapes.npz", dataset)}


def gso_files(section: dict | None, cache: Path) -> dict[str, Path]:
    """{published path: sprite file} of the section."""
    return {sp["src"]: cache / "sprites" / Path(sp["src"]).name
            for sheets in (section or {}).get("sprites", {}).values() for sp in sheets}
