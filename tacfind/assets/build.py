"""Asset build of the GSO dataset objects: for every object of the labels file (`configs/objects/gso67_parts.yaml`)
a point cloud with per-point part, rigidity, friction and density, its mass properties under the part model, and a
MuJoCo model (CoACD collision pieces with per-part contact values, explicit inertial), checked in MuJoCo. Runs where
the GSO meshes live (the shared server); settings in `configs/assets/gso67.yaml`.

    python -m tacfind.assets.build <data dir> <out dir> [key=value ...] [object names]
    python -m tacfind.assets.build manifest <out dir> configs/objects/gso67_manifest.json

Reads `<data dir>/msj/models/<name>/model.obj` + `texture.png`. Writes per object `<out dir>/<name>/`: `cloud.npz`,
`object.xml`, `visual.obj`, `texture.png`; and `<out dir>/summary.json` (one entry per object, read by the report).
"""

import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from tacfind.assets import collision, mass, materials, mjcf, parts, rigidity, surface
from tacfind.proc import set_title

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "assets" / "gso67.yaml"


def load_config(overrides: list[str] = ()) -> dict:
    """The build settings with command-line `key=value` overrides (plain dict)."""
    return OmegaConf.to_container(OmegaConf.merge(OmegaConf.load(CONFIG), OmegaConf.from_dotlist(list(overrides))))


def cloud_features(label: np.ndarray, mats: list[materials.Material], k5: np.ndarray) -> dict[str, np.ndarray]:
    """Per-point nominal rigidity [0, 1] (from the part's K5, `k5` (n_parts, 3) N/mm), friction and material density
    (kg/m^3) of labelled points."""
    pick = lambda f: np.array([getattr(m, f)[0] for m in mats], np.float32)[label]  # noqa: E731
    return {"rigidity": rigidity.rigidity(k5[:, 0]).astype(np.float32)[label], "friction": pick("friction"),
            "density": pick("density")}


def mass_range(spec: dict, model: dict, part_specs: list[dict], cfg: dict, mats: list) -> tuple[float, list, str]:
    """The object's mass estimate (kg), its range [lo, hi] (kg) and how it was obtained."""
    if "mass" in spec:
        m = spec["mass"]
        return m["g"] / 1e3, [r / 1e3 for r in m["range"]], m["how"]
    lo, hi = ([mass.part_masses([p | {"density": mt.density[k]} for p, mt in zip(part_specs, mats)],
                                model["part_volume"], model["part_area"], None).sum() for k in (1, 2)])
    s = cfg["model_mass_spread"]
    return float(model["mass"]), [lo * (1 - s), hi * (1 + s)], "material x volume (hollow parts: surface x wall)"


def dense_scan(verts: np.ndarray, faces: np.ndarray, n: int, seed: int) -> np.ndarray:
    """(n, 3) area-uniform scan points for the felt-vs-scan distance (as dense as the felt samples, so point spacing
    does not bias it)."""
    rng = np.random.default_rng(seed + 1)
    return surface.sample_surface(verts, faces, np.zeros((0, 2)), np.zeros((len(faces), 3), int), None, n, rng)["xyz"]


def felt_of_model(path: Path, scan: np.ndarray, n: int, seed: int) -> dict:
    """Felt-vs-scan distances (mm, see `collision.chamfer`) of the collision geoms MuJoCo compiled from `path`."""
    m = mjcf.load(path)
    felt = collision.felt_surface(mjcf.collision_meshes(m), n, np.random.default_rng(seed + 2))
    return collision.chamfer(scan, felt)


def collide(verts, faces, cloud, label, n_parts, cfg, rng) -> tuple[list, np.ndarray, dict, float]:
    """CoACD pieces at the first threshold whose felt surface is within target (else the closest one), their parts,
    the felt-vs-scan distances of the pieces and the threshold used."""
    n, best = cfg["felt_points"], None
    scan = dense_scan(verts, faces, n, cfg["seed"])
    for th in cfg["coacd"]["thresholds"]:
        pieces = collision.decompose(verts, faces, th, cfg["coacd"]["max_hulls"], cfg["seed"])
        dist = collision.chamfer(scan, collision.felt_surface(pieces, n, rng))
        if best is None or dist["mean"] < best[1]["mean"]:
            best = (pieces, dist, th)
        if dist["mean"] <= cfg["coacd"]["target_mm"]:
            break
    pieces, dist, th = best
    return pieces, collision.piece_parts(pieces, cloud, label, n_parts), dist, th


def rest_pass(r: dict, rest: dict, extra_mm: float) -> bool:
    """A rest test passes when the state stays finite, settles and neither penetrates nor sinks beyond the limits."""
    deep = r["penetration_mm"] < rest["max_penetration_mm"] + extra_mm and r["sink_mm"] < rest["max_sink_mm"] + extra_mm
    return r["finite"] and r["speed"] < rest["max_speed"] and r["spin"] < rest["max_spin"] and deep


def build_object(name: str, spec: dict, data: Path, out: Path, cfg: dict) -> dict:
    """Cloud, mass model, MJCF and checks of one object; returns its summary entry (SI units unless named)."""
    table = materials.load(REPO / cfg["materials"])
    model_dir, obj_dir = data / "msj" / "models" / name, out / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    verts, faces, uvs, fuv = surface.read_textured_obj(model_dir / "model.obj")
    rng = np.random.default_rng(cfg["seed"])
    s = surface.sample_surface(verts, faces, uvs, fuv, Image.open(model_dir / "texture.png"), cfg["points"], rng)
    names = list(spec["parts"])
    mats = [table[spec["parts"][p]["material"]] for p in names]
    k5 = rigidity.part_k5(name, names)
    label = parts.assign_parts(s["xyz"], s["rgb"], names, spec.get("rule", []))
    part_specs = [{"density": mt.density[0], "wall": mt.wall, "hollow": bool(spec["parts"][p].get("hollow", False)),
                   "share": spec["parts"][p].get("share")} for p, mt in zip(names, mats)]
    model = mass.mass_model(verts, faces, s["xyz"], label, float(s["area"]), part_specs,
                            spec["mass"]["g"] / 1e3 if "mass" in spec else None, cfg["voxels"])
    total, rng_kg, how = mass_range(spec, model, part_specs, cfg, mats)
    pieces, piece_part, dist, th = collide(verts, faces, s["xyz"], label, len(names), cfg, rng)
    np.savez_compressed(obj_dir / "cloud.npz", xyz=s["xyz"].astype(np.float32), normal=s["normal"].astype(np.float32),
                        rgb=s["rgb"], part=label.astype(np.int16),
                        subset=surface.farthest_subset(s["xyz"], cfg["subset"]),
                        part_names=np.array(names), part_materials=np.array([m.name for m in mats]),
                        **cloud_features(label, mats, k5))
    shutil.copy(model_dir / "model.obj", obj_dir / mjcf.VISUAL[0])
    shutil.copy(model_dir / "texture.png", obj_dir / mjcf.VISUAL[1])
    contacts = [materials.contact(m) for m in mats]
    mjcf.write_mjcf(obj_dir / "object.xml", name, pieces, piece_part, contacts, names, model["mass"], model["com"],
                    model["inertia"])
    dist = felt_of_model(obj_dir / "object.xml", dense_scan(verts, faces, cfg["felt_points"], cfg["seed"]),
                         cfg["felt_points"], cfg["seed"])
    checks = {kind: mjcf.check(obj_dir / "object.xml", model["mass"], model["com"], model["inertia"], kind == "rigid")
              for kind in ("material", "rigid")}
    widest = max(c["solimp"][2] for c in contacts) * 1e3
    for kind, extra in (("material", widest), ("rigid", 0.0)):
        checks[kind]["pass"] = rest_pass(checks[kind], cfg["rest"], extra)
    return summary_entry(name, spec, names, mats, k5, label, model, (total, rng_kg, how), verts, pieces, dist, th,
                         checks)


def summary_entry(name, spec, names, mats, k5, label, model, est, verts, pieces, dist, th, checks) -> dict:
    """The JSON entry of one object (mass in g, lengths in mm, inertia in kg m^2)."""
    centre = (verts.min(0) + verts.max(0)) / 2
    eig = lambda i: sorted(np.linalg.eigvalsh(i).tolist())  # noqa: E731
    part_rows = [{"name": n, "material": m.name, "hollow": bool(spec["parts"][n].get("hollow", False)),
                  "share": float((label == k).mean()), "mass_g": 1e3 * float(model["part_mass"][k]),
                  "volume_cm3": 1e6 * float(model["part_volume"][k]),
                  "density_eff": (float(model["part_mass"][k] / model["part_volume"][k])
                                  if model["part_volume"][k] else None),
                  "k5": [None if np.isinf(x) else x for x in k5[k].tolist()], "rigidity": float(rigidity.rigidity(k5[k, 0])),
                  "rigidity_range": rigidity.rigidity(k5[k, 1:]).tolist(), "friction": m.friction[0],
                  "friction_range": m.friction[1:], "density": m.density[0], "density_range": m.density[1:]}
                 for k, (n, m) in enumerate(zip(names, mats))]
    total, rng_kg, how = est
    return {"name": name, "parts": part_rows, "composite": len(set(m.name for m in mats)) > 1,
            "mass_g": 1e3 * total, "mass_range_g": [1e3 * r for r in rng_kg], "mass_how": how,
            "com_offset_mm": (1e3 * (model["com"] - centre)).tolist(),
            "com_vs_uniform_mm": 1e3 * float(np.linalg.norm(model["com"] - model["uniform"]["com"])),
            "inertia": eig(model["inertia"]), "inertia_uniform": eig(model["uniform"]["inertia"]),
            "voxel_mm": 1e3 * model["voxel"], "voxels": model["voxels"], "pieces": len(pieces), "coacd_threshold": th,
            "felt_mm": dist, "checks": checks, "note": spec.get("note"),
            "doubt": spec.get("doubt")}


def worker(jobs: list[tuple[str, dict]], data: Path, out: Path, cfg: dict) -> list[dict]:
    """Build `jobs` in this process; a failing object becomes an entry with its error."""
    set_title("gso67_assets")
    import torch
    torch.set_num_threads(2)
    done = []
    for name, spec in jobs:
        try:
            done.append(build_object(name, spec, data, out, cfg))
        except Exception as e:  # reported in the summary, the others go on
            done.append({"name": name, "error": f"{type(e).__name__}: {e}"})
        print(name, "error" if "error" in done[-1] else "ok", flush=True)
    return done


def build_all(data: Path, out: Path, cfg: dict, only: list[str] | None = None) -> list[dict]:
    """Build every labelled object (or `only` these) with `cfg['workers']` processes; writes summary.json (merged
    with earlier entries of objects not rebuilt)."""
    labels = OmegaConf.to_container(OmegaConf.load(REPO / cfg["labels"]))["objects"]
    jobs = [(n, s) for n, s in labels.items() if not only or n in only]
    w = max(1, min(cfg["workers"], len(jobs)))
    with ProcessPoolExecutor(w) as pool:
        entries = [e for part in pool.map(worker, [jobs[k::w] for k in range(w)], [data] * w, [out] * w, [cfg] * w)
                   for e in part]
    path = out / "summary.json"
    old = {e["name"]: e for e in json.loads(path.read_text())} if path.is_file() else {}
    merged = old | {e["name"]: e for e in entries}
    path.write_text(json.dumps([merged[n] for n in labels if n in merged], indent=1))
    return entries


def refelt(data: Path, out: Path, cfg: dict) -> None:
    """Re-measure the felt-vs-scan distance of every built object from its object.xml (summary.json updated)."""
    entries = json.loads((out / "summary.json").read_text())
    for e in entries:
        if "error" not in e:
            verts, faces, _, _ = surface.read_textured_obj(data / "msj" / "models" / e["name"] / "model.obj")
            scan = dense_scan(verts, faces, cfg["felt_points"], cfg["seed"])
            e["felt_mm"] = felt_of_model(out / e["name"] / "object.xml", scan, cfg["felt_points"], cfg["seed"])
    (out / "summary.json").write_text(json.dumps(entries, indent=1))


def manifest(out: Path) -> dict:
    """{name: {file: [bytes, sha256 first 16 hex]}, ...} of every built object folder listed in summary.json: the
    committed record (`configs/objects/gso67_manifest.json`) of the files the build made."""
    entries = [e for e in json.loads((out / "summary.json").read_text()) if "error" not in e]
    files = ("cloud.npz", "object.xml", *mjcf.VISUAL)
    return {e["name"]: {f: [(out / e["name"] / f).stat().st_size,
                            hashlib.sha256((out / e["name"] / f).read_bytes()).hexdigest()[:16]] for f in files}
            for e in entries}


if __name__ == "__main__":
    set_title("gso67_assets")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    if sys.argv[1] == "manifest":   # python -m tacfind.assets.build manifest <out dir> <manifest.json>
        Path(sys.argv[3]).write_text(json.dumps(manifest(Path(sys.argv[2])), indent=1) + "\n")
        sys.exit()
    if sys.argv[1] == "felt":       # python -m tacfind.assets.build felt <data dir> <out dir>: re-measure every object
        refelt(Path(sys.argv[2]), Path(sys.argv[3]), load_config())
        sys.exit()
    args = [a for a in sys.argv[3:] if "=" in a]
    only = [a for a in sys.argv[3:] if "=" not in a]
    result = build_all(Path(sys.argv[1]), Path(sys.argv[2]), load_config(args), only or None)
    print(f"built {sum('error' not in e for e in result)} / {len(result)}")
