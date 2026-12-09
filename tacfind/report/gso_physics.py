"""Estimated physical values of the GSO dataset objects for the report's Objects tab: reads the asset build's
`summary.json` (`tacfind.assets.build`) and the point-cloud sprite sheets (`tacfind.report.gso_clouds`) brought back
into `runs/dev/gso67/`, plus the material table, and adds them to the page data as `gso.physics`;
`docs/report/src/gso_phys.js` draws them inside the section "GSO dataset: 67 objects".
"""

import json
from pathlib import Path

import numpy as np
import yaml
from matplotlib import colormaps

from tacfind.assets.materials import TABLE, load
from tacfind.assets.mjcf import PALETTE
from tacfind.report.gso_clouds import COLOURINGS, RIGIDITY_MAP, VIEW

FOLDER = "gso67"   # runs/dev/gso67/ (asset build results) and the published folder of the cloud sprites
KEEP = ("name", "parts", "composite", "mass_g", "mass_range_g", "mass_how", "com_offset_mm", "com_vs_uniform_mm",
        "inertia", "inertia_uniform", "pieces", "coacd_threshold", "soft", "note", "doubt", "error")


def hexcolour(rgb) -> str:
    """#rrggbb of an (r, g, b) in [0, 1]."""
    return "#" + "".join(f"{int(round(255 * c)):02x}" for c in rgb[:3])


def physics_section(cache: Path, table: Path = TABLE) -> dict | None:
    """The page data of the physical values; None without `cache`/summary.json.

    Returns:
        {materials: [{name, density, friction, stiffness, rigidity (nominal, low, high), source}], rigidity
        {soft, rigid} Pa, softness (the proposed map), palette [#hex per part index], scale [#hex at rigidity 0, 0.1,
        ... 1], views, sprites {colouring: {src, cols, rows, w, h}} (cell = the three views side by side), objects:
        [summary entry (`KEEP`, felt_mm.mean, rest results) + cell (index into every sheet) or null]}.
    """
    if not (cache / "summary.json").is_file():
        return None
    rows, softness = load(table)
    anchors = yaml.safe_load(table.read_text())["rigidity"]
    entries = json.loads((cache / "summary.json").read_text())
    sprites, cell = {}, {}
    for how in COLOURINGS:
        meta = cache / "sprites" / f"cloud_{how}.json"
        if meta.is_file():
            grid = json.loads(meta.read_text())
            cell = {Path(f).stem.rsplit("_", 1)[0]: k for k, f in enumerate(grid.pop("images"))}
            grid.pop("quality", None)
            sprites[how] = {"src": f"{FOLDER}/cloud_{how}.webp", **grid}
    objects = []
    for e in entries:
        o = {k: e.get(k) for k in KEEP}
        if "error" not in e:
            o |= {"felt_mm": round(e["felt_mm"]["mean"], 2), "felt_p95_mm": round(e["felt_mm"]["p95"], 1),
                  "rest": {k: {"pass": c["pass"], "tilt_deg": round(c["tilt_deg"], 1),
                               "penetration_mm": round(c["penetration_mm"], 2), "mass_err": c["mass_err"],
                               "inertia_err": c["inertia_err"]} for k, c in e["checks"].items()}}
        objects.append(o | {"cell": cell.get(e["name"])})
    return {"materials": [{"name": m.name, "density": m.density, "friction": m.friction, "stiffness": m.stiffness,
                           "rigidity": [round(r, 3) for r in m.rigidity], "source": m.source} for m in rows.values()],
            "rigidity": anchors, "softness": softness, "palette": [hexcolour(c) for c in PALETTE],
            "scale": [hexcolour(colormaps[RIGIDITY_MAP](x)) for x in np.linspace(0, 1, 11)],
            "views": ["Three-quarter", "Side", "From above"], "view_px": list(VIEW), "sprites": sprites,
            "objects": objects}


def physics_files(section: dict | None, cache: Path) -> dict[str, Path]:
    """{published path: sprite file} of the section."""
    return {sp["src"]: cache / "sprites" / Path(sp["src"]).name for sp in (section or {}).get("sprites", {}).values()}
