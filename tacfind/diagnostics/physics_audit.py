"""Audit of the object set against the simulation's simplified object physics (physics-gap check, part 1).

The simulation makes every object one rigid body with a uniform-density solid's centre of mass and inertia, one
friction and one contact stiffness (`scene.add_object`, `ycb.py`). This module estimates, per object in use, how far
a real object would be from that: it voxelises each visual scan (ray parity), puts mass on the voxels under a stated
assumption about the real object (thin shell, settled liquid, a dense part along the long axis, a dense rim) and
compares the centre of mass (mm) and principal moments (%) with the uniform solid; plus MuJoCo's own thin-shell
inertia of the scan. Friction parts, stiffness class and contents are annotated by hand (`NOTES`, estimates).

    python -m tacfind.diagnostics.physics_audit runs/dev/physics_gap/audit      # server: loads all 56 scans
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from tacfind.envs import ycb

ROOT = Path(__file__).resolve().parents[2] / "third_party"
RHO = {"plastic": 1050.0, "metal": 7850.0, "glass": 2500.0, "rubber": 1100.0, "leather": 900.0}  # kg/m^3, nominal
RANDOM_COM_MM = 4.0  # the training randomisation's +-4 mm per axis
# name: (kind, stiffness, mass model, friction parts, estimate (com mm, inertia %) when no model is computed).
# Models: ("shell",) hollow thin wall, used when the scan's implied density < half the material's (else the scan
# already has the walls); ("mixshell", a) a of the mass on the surface; ("split", thin|thick, thr, rho_dense,
# rho_light) slabs across the long axis thinner / thicker than thr x the median slab are the dense part; ("fill",
# wall kg, rho_liquid) liquid settled at the wide end of the long axis, wall mass on the surface; ("radial", f, rho
# rim, rho) rim beyond f of the radius in the plane of the two longest axes.
H, P = ("shell",), "uniform plastic"
hol = lambda stiff="rigid", rub=P: ("hollow", stiff, H, rub, None)  # noqa: E731
est = lambda kind, com, inertia, rub=P, stiff="rigid": (kind, stiff, None, rub, (com, inertia))  # noqa: E731
NOTES = {
    **{f: hol("compliant") for f in ("a_cups", "b_cups", "e_cups", "h_cups")},
    **{f"{p}_lego_duplo": hol() for p in "acdeg"},
    **{f: hol() for f in ("apple", "banana", "lemon", "orange", "peach", "pear", "plum", "strawberry")},
    "golf_ball": est("solid", 0.0, 5.0, "uniform"), "dice": est("solid", 0.0, 0.0),
    "rubiks_cube": ("hollow", "rigid", ("mixshell", 0.5), "stickers vs plastic edges (small); layers turn", None),
    "mug": hol(rub="uniform"), "bowl": hol(rub="uniform"), "plate": hol(rub="uniform"),
    "pitcher_base": hol("compliant", "uniform"), "large_marker": hol(rub="cap vs barrel (small)"),
    "tennis_ball": hol("compliant", "uniform felt"),
    "bleach_cleanser": ("liquid", "compliant", ("fill", 0.08, 1100.0), "paper label on the sides (touched)", None),
    "mustard_bottle": ("liquid", "compliant", ("fill", 0.05, 1050.0), "paper label on the sides (touched)", None),
    "windex_bottle": ("liquid", "compliant", ("fill", 0.12, 1000.0), "label on the sides; trigger head", None),
    "power_drill": est("multi", 15.0, 30.0, "rubber overmould on the grip (often touched)"),
    "fork": est("solid", 0.0, 0.0), "spoon": est("solid", 0.0, 0.0), "spatula": est("solid", 2.0, 5.0),
    **{f"{k}_screwdriver": ("multi", "rigid", ("split", "thin", 0.5, 7850.0, 1150.0),
                            "rubber / plastic grip vs steel shaft", None) for k in ("flat", "phillips")},
    **{f"{k}_clamp": est("multi", 3.0, 5.0, "rubber jaw pads (touched at the tips)") for k in ("medium", "large")},
    "baseball": est("solid", 0.0, 5.0, "leather with raised seams"),
    "tuna_fish_can": est("filled", 1.0, 3.0, "paper label on the side"),
    "tomato_soup_can": est("liquid", 2.0, 5.0, "paper label on the side (touched); the soup sloshes"),
    "master_chef_can": est("filled", 3.0, 5.0, "paper label, plastic lid"),
    "potted_meat_can": est("filled", 1.0, 3.0, "paper label on the side"),
    "adjustable_wrench": est("solid", 1.0, 2.0, "uniform steel"),
    "hammer": ("multi", "rigid", ("split", "thick", 2.0, 7850.0, 700.0), "steel head vs wood handle", None),
    "skillet_lid": ("multi", "rigid", ("radial", 0.92, 7850.0, 2500.0), "glass vs steel rim vs knob", None),
    "gelatin_box": est("filled", 3.0, 5.0, "uniform cardboard", "compliant"),
    "pudding_box": est("filled", 3.0, 5.0, "uniform cardboard", "compliant"),
    "cracker_box": est("filled", 8.0, 10.0, "uniform cardboard", "compliant"),
    "sponge": est("soft", 0.0, 0.0, "abrasive scrub side vs foam side", "soft"),
    "chain": ("deformable", "deformable", None, "uniform steel", None),
    "scissors": ("articulated", "articulated", ("split", "thin", 0.6, 7850.0, 1150.0),
                 "plastic handles vs steel blades", None),
    "padlock": est("articulated", 2.0, 3.0, "uniform metal; the shackle moves"),
    **{f"{p}_toy_airplane": est("set part", 0.0, 0.0) for p in "bcd"},
    "a_marbles": est("solid", 0.0, 0.0, "uniform glass"),
}


def voxelize(verts: np.ndarray, faces: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Inside voxels of a closed surface by ray parity along x.

    Returns:
        centres (M, 3) m of the inside voxels, their (M, 3) int grid indices, rays skipped for an odd hit count.
    """
    lo, off = verts.min(0) - h, 0.5137  # off: rays avoid vertices and edges on the grid
    n = np.ceil((verts.max(0) + h - lo) / h).astype(int)
    tri = verts[faces]  # (F, 3, 3)
    c0 = np.ceil((tri[..., 1:].min(1) - lo[1:]) / h - off).astype(int)  # (F, 2) first ray (y, z) in the bbox
    c1 = np.floor((tri[..., 1:].max(1) - lo[1:]) / h - off).astype(int)
    cnt = np.clip(c1 - c0 + 1, 0, None)
    per = cnt[:, 0] * cnt[:, 1]
    t = np.repeat(np.arange(len(tri)), per)
    k = np.arange(per.sum()) - np.repeat(np.cumsum(per) - per, per)
    iy, iz = c0[t, 0] + k // cnt[t, 1], c0[t, 1] + k % cnt[t, 1]
    p = lo[1:] + (np.stack([iy, iz], 1) + off) * h  # (R, 2) ray points
    a, b, c = tri[t, 0], tri[t, 1], tri[t, 2]
    v0, v1, v2 = b[:, 1:] - a[:, 1:], c[:, 1:] - a[:, 1:], p - a[:, 1:]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(den == 0, np.nan, den)
    s, r = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    hit = (s >= 0) & (r >= 0) & (s + r <= 1)
    x = (a[:, 0] + s * (b[:, 0] - a[:, 0]) + r * (c[:, 0] - a[:, 0]))[hit]
    ray = (iy * n[2] + iz)[hit]
    order = np.lexsort((x, ray))
    ray, x = ray[order], x[order]
    _, counts = np.unique(ray, return_counts=True)
    even = np.repeat(counts % 2 == 0, counts)
    ray, x = ray[even], x[even]
    xa, xb, rr = x[0::2], x[1::2], ray[0::2]
    i0, i1 = np.ceil((xa - lo[0]) / h - 0.5).astype(int), np.floor((xb - lo[0]) / h - 0.5).astype(int)
    m = np.clip(i1 - i0 + 1, 0, None)
    ix = np.repeat(i0, m) + np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)
    rr = np.repeat(rr, m)
    idx = np.stack([ix, rr // n[2], rr % n[2]], 1)
    centres = lo + (idx + [0.5, off, off]) * h
    return centres, idx, int((counts % 2).sum())


def moments(p: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre of mass (3,) and sorted principal moments (3,) of point masses w (M,) at p (M, 3)."""
    com = (w[:, None] * p).sum(0) / w.sum()
    r = p - com
    inertia = np.eye(3) * (w * (r * r).sum(1)).sum() - (w[:, None, None] * r[:, :, None] * r[:, None, :]).sum(0)
    return com, np.sort(np.linalg.eigvalsh(inertia))


def surface(idx: np.ndarray) -> np.ndarray:
    """(M,) bool: voxels with an empty face neighbour."""
    g = np.zeros(idx.max(0) + 3, bool)
    g[tuple((idx + 1).T)] = True
    full = np.logical_and.reduce([np.roll(g, s, a) for a in range(3) for s in (1, -1)])
    return ~full[tuple((idx + 1).T)]


def model_weights(model: tuple, p: np.ndarray, idx: np.ndarray, mass: float, h: float) -> tuple[np.ndarray, str]:
    """Per-voxel masses (M,) under a model, and the assumption in words."""
    surf, kind = surface(idx), model[0]
    ext = p.max(0) - p.min(0)
    ax = int(ext.argmax())
    if kind == "shell":
        return surf * mass / surf.sum(), "thin uniform wall (mass on the surface voxels)"
    if kind == "mixshell":
        a = model[1]
        return a * mass * surf / surf.sum() + (1 - a) * mass / len(p), f"{a:.0%} of the mass on the surface"
    if kind == "split":
        _, sel, thr, rd, rl = model
        slab = idx[:, ax] - idx[:, ax].min()
        area = np.bincount(slab)
        a = area[slab] / np.median(area[area > 0])
        dense = a < thr if sel == "thin" else a > thr
        rho = np.where(dense, rd, rl)
        return rho * mass / rho.sum(), (f"slabs across the long axis {'thinner' if sel == 'thin' else 'thicker'} than "
                                        f"{thr} x the median are {rd:.0f} kg/m^3, the rest {rl:.0f}")
    if kind == "fill":
        _, wall, rho = model
        slab = idx[:, ax] - idx[:, ax].min()
        area = np.bincount(slab)
        q = max(1, len(area) // 7)
        sign = 1 if area[:q].mean() >= area[-q:].mean() else -1  # liquid settles at the wide end (the base)
        inner = np.flatnonzero(~surf)
        n_fill = min(len(inner), int(round((mass - wall) / rho / h ** 3)))
        filled = inner[np.argsort(sign * p[inner, ax])[:n_fill]]
        w = surf * wall / surf.sum()
        w[filled] += (mass - wall) / max(n_fill, 1)
        return w, (f"{wall * 1e3:.0f} g wall on the surface, liquid {rho:.0f} kg/m^3 settled at the wide end, "
                   f"fill {n_fill / max(len(inner), 1):.0%} of the inside")
    if kind == "radial":
        _, f, rd, rl = model
        plane = [i for i in range(3) if i != int(ext.argmin())]
        r = np.linalg.norm(p[:, plane] - p[:, plane].mean(0), axis=1)
        rho = np.where(r > f * r.max(), rd, rl)
        return rho * mass / rho.sum(), f"rim beyond {f} of the radius {rd:.0f} kg/m^3, the rest {rl:.0f}"
    raise ValueError(kind)


def mujoco_shell(name: str, mass: float) -> dict:
    """MuJoCo's solid vs thin-shell inertia of the scan (what `objects.inertia: shell` simulates)."""
    out = {}
    for kind in ("solid", "shell"):
        spec = mujoco.MjSpec()
        mesh = spec.add_mesh(name="v", file=str(ROOT / ycb.MESH_DIR / name / "textured.obj"))
        if kind == "shell":
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        spec.worldbody.add_body().add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="v", mass=mass)
        m = spec.compile()
        out[kind] = (m.body_ipos[1].copy(), np.sort(m.body_inertia[1]))
    (c0, i0), (c1, i1) = out["solid"], out["shell"]
    return {"com_mm": float(np.linalg.norm(c1 - c0) * 1e3), "inertia_pct": float(np.abs(i1 / i0 - 1).max() * 100)}


def audit_one(name: str) -> dict:
    """One row of the audit (module docstring)."""
    mass, material, split = ycb.OBJECTS[name]
    kind, stiff, model, friction, guess = NOTES[name]
    verts, faces, volume = ycb.load_mesh(ROOT, name)
    ext = verts.max(0) - verts.min(0)
    h = float(np.clip(ext.max() / 120, 0.6e-3, 3e-3))
    p, idx, odd = voxelize(verts, faces, h)
    com_u, mom_u = moments(p, np.full(len(p), mass / len(p)))
    rho_impl = mass / volume
    row = {"object": name, "split": "zero-shot" if split == "heldout" else "train", "size_mm": sorted(
        np.round(ext * 1e3).astype(int).tolist(), reverse=True), "mass_kg": mass, "material": material,
        "kind": kind, "stiffness": stiff, "friction_parts": friction, "implied_density": round(rho_impl),
        "voxel_volume_err_pct": round((len(p) * h ** 3 / volume - 1) * 100, 1), "odd_rays": odd,
        "mujoco_shell": mujoco_shell(name, mass)}
    hollow_ok = model == H and rho_impl > 0.5 * RHO[material]
    if model is None or hollow_ok:
        row |= {"com_mm": guess[0] if guess else None, "inertia_pct": guess[1] if guess else None,
                "basis": "estimate" if guess else "not applicable (not a rigid body)"}
        if hollow_ok:
            row |= {"com_mm": 0.0, "inertia_pct": 0.0, "basis": f"computed: the scan's solid already has the walls "
                    f"(implied density {rho_impl:.0f} kg/m^3 vs {RHO[material]:.0f})"}
    else:
        w, why = model_weights(model, p, idx, mass, h)
        com, mom = moments(p, w)
        row |= {"com_mm": round(float(np.linalg.norm(com - com_u) * 1e3), 1),
                "inertia_pct": round(float(np.abs(mom / mom_u - 1).max() * 100), 1),
                "basis": f"computed under assumption: {why}"}
    mass_bad = name in ycb.MASS_NOTE and not 0.3 < rho_impl / RHO[material] < 1.5
    row["mass_flag"] = bool(mass_bad)
    row["severity"] = round(severity(row), 2)
    return row


def severity(r: dict) -> float:
    """Heuristic ranking: centre-of-mass error beyond the +-4 mm randomisation (per 4 mm), inertia error (per 50 %),
    a differently rubbing part (0.5), compliance (compliant 0.5, articulated 1, soft 1.5, deformable 3), a listed
    mass that does not fit the scan (1.5)."""
    com = r["com_mm"] if r["com_mm"] is not None else 0.0
    inertia = r["inertia_pct"] if r["inertia_pct"] is not None else 0.0
    stiff = {"rigid": 0, "compliant": 0.5, "articulated": 1, "soft": 1.5, "deformable": 3}[r["stiffness"]]
    rub = 0.0 if r["friction_parts"].startswith("uniform") else 0.5
    return (max(0.0, com - RANDOM_COM_MM) / RANDOM_COM_MM + min(abs(inertia), 200) / 50 + rub + stiff
            + 1.5 * r["mass_flag"])


def markdown(rows: list[dict]) -> str:
    """Compact table, most severe first."""
    head = ("| object | split | size mm | mass kg | kind | stiffness | CoM err mm | inertia err % | basis | "
            "friction parts | severity |\n" + "|---" * 11 + "|\n")
    fmt = lambda v: "n/a" if v is None else f"{v:g}"  # noqa: E731
    return head + "".join(
        f"| {r['object']} | {r['split']} | {'x'.join(map(str, r['size_mm']))} | {r['mass_kg']:g}"
        f"{' (mass?)' if r['mass_flag'] else ''} | {r['kind']} | {r['stiffness']} | {fmt(r['com_mm'])} | "
        f"{fmt(r['inertia_pct'])} | {r['basis'].split(':')[0]} | {r['friction_parts']} | {r['severity']} |\n"
        for r in rows)


def main(out: Path) -> None:
    rows = sorted((audit_one(n) for n in ycb.OBJECTS), key=lambda r: -r["severity"])
    big = [r["object"] for r in rows if r["com_mm"] is not None and r["com_mm"] > RANDOM_COM_MM]
    summary = {"objects": len(rows), "com_err_above_4mm": len(big), "com_err_above_4mm_objects": big,
               "computed": sum(r["basis"].startswith("computed") for r in rows)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    (out / "audit.md").write_text(markdown(rows) + f"\n{json.dumps(summary)}\n")
    print(markdown(rows[:15]), summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
