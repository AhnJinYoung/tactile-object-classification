"""Google Scanned Objects (GSO) catalogue for the report's Objects tab: what the dataset says about each object and
what we measure on its mesh, written to one JSON file that `tacfind.report.page` inlines (`docs/report/src/gso.js`
draws the table). Runs where the dataset lives (the shared server), never in training.

Sources: the official GSO release on Gazebo Fuel (owner GoogleResearch: the model listing with categories, and per
object `metadata.pbtxt` and `model.sdf`), fetched by `fetch`; and the MuJoCo port kevinzakka/mujoco_scanned_objects
(`models/<name>/model.obj` visual mesh, `model_collision_*.obj` V-HACD pieces), cloned next to it as `msj/`.

    python -m tacfind.report.gso_catalogue fetch <data dir>          # metadata into <data dir>/fuel/
    python -m tacfind.report.gso_catalogue build <data dir> <out.json>
"""

import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from tacfind.envs.ycb import LIMITS
from tacfind.proc import set_title

FUEL = "https://fuel.gazebosim.org/1.0/GoogleResearch/models"
FILES = ("metadata.pbtxt", "model.sdf")
# our reading of a category as soft or deformable in reality (the dataset models every object as one rigid body)
SOFT = {"Shoe": "shoe", "Bag": "bag", "Stuffed Toys": "plush toy", "Hat": "hat"}


def get(url: str) -> bytes:
    """Body of a public URL (no credentials), with three tries."""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError as e:
            if attempt == 2 or getattr(e, "code", None) == 404:
                raise


def fetch(data: Path, workers: int = 8) -> None:
    """Write the Fuel listing (`fuel/listing.json`) and each model's metadata.pbtxt and model.sdf into `data`/fuel/."""
    out, listing, page = data / "fuel", [], 1
    while True:
        try:
            batch = json.loads(get(f"{FUEL}?per_page=100&page={page}"))
        except urllib.error.HTTPError as e:  # Fuel answers 404 past the last page
            if e.code != 404:
                raise
            break
        listing, page = listing + batch, page + 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "listing.json").write_text(json.dumps(listing, indent=1))

    def one(job: tuple[str, str]) -> str | None:  # the job's error, if any
        name, file = job
        if not (path := out / name / file).is_file():
            path.parent.mkdir(exist_ok=True)
            try:
                path.write_bytes(get(f"{FUEL}/{urllib.parse.quote(name)}/tip/files/{file}"))
            except OSError as e:
                return f"{name}/{file}: {e}"
        return None

    with ThreadPoolExecutor(workers) as pool:
        errors = [e for e in pool.map(one, [(m["name"], f) for m in listing for f in FILES]) if e]
    print(f"fetched {len(listing)} models into {out}; {len(errors)} files failed", *errors, sep="\n")


def parse_metadata(text: str) -> dict:
    """{description, categories: [str], annotations: {key: value}} of a GSO metadata.pbtxt."""
    field = lambda key: re.search(rf'^{key}: "(.*)"', text, re.M)  # noqa: E731
    return {"description": (m := field("description")) and m.group(1).encode().decode("unicode_escape"),
            "categories": re.findall(r'categories \{\s*first: "([^"]*)"', text),
            "annotations": dict(re.findall(r'annotations \{\s*key: "([^"]*)"\s*value: "([^"]*)"', text))}


def parse_inertial(text: str) -> dict | None:
    """Mass (kg), centre of mass (m, link frame, from the inertial pose) and inertia (kg m^2: ixx iyy izz ixy ixz
    iyz) of the first `<inertial>` of an SDF; None when it has none. Missing sub-fields are None."""
    if not (block := re.search(r"<inertial>(.*?)</inertial>", text, re.S)):
        return None
    tag = lambda t, s=block.group(1): (m := re.search(rf"<{t}>\s*([^<]*?)\s*</{t}>", s)) and m.group(1)  # noqa: E731
    pose, inertia = tag("pose"), re.search(r"<inertia>(.*?)</inertia>", block.group(1), re.S)
    mass = tag("mass")
    return {"mass_kg": float(mass) if mass else None,
            "com_m": [float(v) for v in pose.split()[:3]] if pose else None,
            "inertia": [float(tag(k, inertia.group(1)) or "nan") for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
            if inertia else None}


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (V, 3) and triangles (F, 3) of an OBJ file (polygons fanned; texture / normal indices dropped)."""
    verts, faces = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            verts.append(line.split()[1:4])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) for t in line.split()[1:]]
            faces += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    v, f = np.asarray(verts, float), np.asarray(faces, int)
    return v, np.where(f > 0, f - 1, f + len(v))  # OBJ indices are 1-based, negative ones count from the end


def mesh_facts(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Facts of a triangle mesh in m: bounding box of the file frame (mm, longest first), enclosed volume (cm^3; the
    signed tetrahedron sum, meaningful when watertight), face count, watertight (every edge, after merging vertices
    closer than 1 um, is shared by exactly two faces)."""
    _, inv = np.unique(np.round(verts / 1e-6).astype(np.int64), axis=0, return_inverse=True)
    f = inv.reshape(-1)[faces]
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    a, b, c = (verts[faces[:, k]] for k in range(3))
    volume = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6)
    return {"size_mm": sorted((1000 * np.ptp(verts, 0)).round(1).tolist(), reverse=True),
            "volume_cm3": round(1e6 * volume, 2), "faces": len(faces), "watertight": bool((counts == 2).all())}


def hand_fit(size_mm: list[float], mass_g: float | None, soft: str | None) -> tuple[str, list[str]]:
    """Our hand's size and mass guide (`ycb.LIMITS`) applied to one object: ("yes" | "no" | "size only", reasons).
    "size only": the size fits but the dataset gives no mass."""
    reasons = [f"soft ({soft})"] if soft else []
    if mass_g is not None and mass_g > 1000 * LIMITS["mass_kg"]:
        reasons.append("too heavy")
    if size_mm[0] > 1000 * LIMITS["longest_m"]:
        reasons.append("too long")
    if size_mm[-1] < 1000 * LIMITS["shortest_m"]:
        reasons.append("too thin")
    return ("no" if reasons else "yes" if mass_g is not None else "size only"), reasons


def object_entry(name: str, listed: dict, data: Path) -> dict:
    """Catalogue row of one object (see `build`)."""
    meta_file, sdf_file = data / "fuel" / name / "metadata.pbtxt", data / "fuel" / name / "model.sdf"
    meta = parse_metadata(meta_file.read_text()) if meta_file.is_file() else {}
    inertial = parse_inertial(sdf_file.read_text()) if sdf_file.is_file() else None
    cats = listed.get("categories") or meta.get("categories") or []
    model = data / "msj" / "models" / name
    entry = {"name": name, "description": meta.get("description") or listed.get("description"),
             "category": cats[0] if cats else None, "brand": meta.get("annotations", {}).get("brand"),
             "annotation_keys": sorted(meta.get("annotations", {})), "sdf_inertial": inertial,
             "in_port": (model / "model.obj").is_file()}
    mass_g = 1000 * inertial["mass_kg"] if inertial and inertial["mass_kg"] is not None else None
    entry["mass_g"] = mass_g
    if entry["in_port"]:
        entry.update(mesh_facts(*read_obj(model / "model.obj")))
        entry["collision_pieces"] = len(list(model.glob("model_collision_*.obj")))
        entry["density_g_cm3"] = mass_g / entry["volume_cm3"] if mass_g and entry["volume_cm3"] > 0 else None
        entry["soft"] = SOFT.get(entry["category"])
        entry["fits"], entry["fit_reasons"] = hand_fit(entry["size_mm"], mass_g, entry["soft"])
    return entry


def build(data: Path, out: Path, workers: int = 8) -> dict:
    """Catalogue of every model of the Fuel listing and of the MuJoCo port (union, sorted by name).

    Returns (and writes to `out`): {sources, limits (ycb.LIMITS), soft_categories, objects: [{name, description,
    category, brand, annotation_keys, sdf_inertial ({mass_kg, com_m, inertia} or null), mass_g (SDF mass or null),
    in_port, and when the port has the mesh: size_mm (file-frame bounding box, longest first), volume_cm3, faces,
    watertight, collision_pieces, density_g_cm3 (computed: SDF mass / mesh volume), soft (our reading of the
    category or null), fits ("yes" | "no" | "size only"), fit_reasons}]}.
    """
    listing = {m["name"]: m for m in json.loads((data / "fuel" / "listing.json").read_text())}
    names = sorted(set(listing) | {p.name for p in (data / "msj" / "models").iterdir() if p.is_dir()})
    with ProcessPoolExecutor(workers) as pool:  # OBJ parsing is CPU-bound
        objects = list(pool.map(object_entry, names, [listing.get(n, {}) for n in names], repeat(data)))
    facts = {"sources": {"metadata": "Gazebo Fuel, GoogleResearch (metadata.pbtxt, model.sdf)",
                         "meshes": "github.com/kevinzakka/mujoco_scanned_objects"},
             "limits": LIMITS, "soft_categories": SOFT, "objects": objects}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(facts, indent=1))
    return facts


if __name__ == "__main__":
    set_title(f"gso_{sys.argv[1]}")
    if sys.argv[1] == "fetch":
        fetch(Path(sys.argv[2]))
    else:
        print(f"{len(build(Path(sys.argv[2]), Path(sys.argv[3]))['objects'])} objects")
