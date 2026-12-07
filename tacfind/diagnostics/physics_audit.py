"""Audit of the object set against the simulation's simplified object physics (physics-gap check, part 1).

The simulation makes every object one rigid body with a uniform-density solid's centre of mass and inertia, one
friction and one contact stiffness (`scene.add_object`, `ycb.py`). This module estimates, per object in use, how far
a real object would be from that: it fills each visual scan with volume points (ray parity) and samples its surface,
puts mass on them under a stated assumption about the real object (thin shell, settled liquid, a dense part along the
long axis) and compares the centre of mass (mm) and principal moments (%) with the uniform solid; plus MuJoCo's own
thin-shell inertia of the scan. Friction parts, stiffness class and contents are annotated by hand (`NOTES`, estimates).

    python -m tacfind.diagnostics.physics_audit runs/dev/physics_gap/audit      # server: loads all 56 scans
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from tacfind.envs import ycb

ROOT = Path(__file__).resolve().parents[2] / "third_party"
RHO = {"plastic": 1050.0, "metal": 7850.0, "glass": 2500.0, "rubber": 1100.0, "leather": 900.0,
       "cardboard": 700.0}  # kg/m^3, nominal material densities (cardboard: the box wall)
RANDOM_COM_MM = 4.0  # the training randomisation's +-4 mm per axis
# name: (kind, stiffness, mass model, friction parts, estimate (com mm, inertia %) when no model is computed).
# Models: ("shell",) hollow thin wall, used when the scan's implied density < half the material's (else the scan
# already has the walls); ("mixshell", a) a of the mass on the surface; ("split", thin|thick, thr, rho_dense,
# rho_light) slabs across the long axis thinner / thicker than thr x the median slab are the dense part; ("fill",
# wall kg, rho_liquid) liquid settled at the wide end of the long axis, wall mass on the surface.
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
    "skillet_lid": ("hollow", "rigid", H, "glass vs steel rim vs plastic knob (knob touched)", None),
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


def solid_points(verts: np.ndarray, faces: np.ndarray, n: int = 220) -> tuple[np.ndarray, np.ndarray, int]:
    """Volume of a closed surface as weighted points: rays along its shortest extent on an n x n grid, the inside
    intervals (ray parity) cut into pieces no longer than the grid step (thin walls across the rays stay exact).

    Returns:
        points (M, 3) m, their volumes (M,) m^3, rays skipped for an odd hit count.
    """
    ax = int(np.argmin(verts.max(0) - verts.min(0)))
    perm = [ax, *[i for i in range(3) if i != ax]]
    v = verts[:, perm]
    lo, off = v.min(0), 0.5137  # off: rays avoid vertices and edges on the grid
    h = float(np.sqrt(np.prod(v.max(0)[1:] - lo[1:])) / n)
    tri = v[faces]  # (F, 3, 3)
    c0 = np.ceil((tri[..., 1:].min(1) - lo[1:]) / h - off).astype(int)  # (F, 2) first ray (y, z) in the bbox
    c1 = np.floor((tri[..., 1:].max(1) - lo[1:]) / h - off).astype(int)
    cnt = np.clip(c1 - c0 + 1, 0, None)
    per = cnt[:, 0] * cnt[:, 1]
    t = np.repeat(np.arange(len(tri)), per)
    k = np.arange(per.sum()) - np.repeat(np.cumsum(per) - per, per)
    iy, iz = c0[t, 0] + k // cnt[t, 1], c0[t, 1] + k % cnt[t, 1]
    q = lo[1:] + (np.stack([iy, iz], 1) + off) * h  # (R, 2) ray points
    a, b, c = tri[t, 0], tri[t, 1], tri[t, 2]
    v0, v1, v2 = b[:, 1:] - a[:, 1:], c[:, 1:] - a[:, 1:], q - a[:, 1:]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(den == 0, np.nan, den)
    s, r = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    hit = (s >= 0) & (r >= 0) & (s + r <= 1)
    x = (a[:, 0] + s * (b[:, 0] - a[:, 0]) + r * (c[:, 0] - a[:, 0]))[hit]
    yz, ray = q[hit], (iy * (c1[:, 1].max() + 2) + iz)[hit]
    order = np.lexsort((x, ray))
    ray, x, yz = ray[order], x[order], yz[order]
    _, counts = np.unique(ray, return_counts=True)
    even = np.repeat(counts % 2 == 0, counts)
    x, yz = x[even], yz[even]
    xa, xb, yz = x[0::2], x[1::2], yz[0::2]
    m = np.ceil((xb - xa) / h).clip(min=1).astype(int)  # pieces per interval
    j = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)
    step = np.repeat((xb - xa) / m, m)
    pts = np.column_stack([np.repeat(xa, m) + (j + 0.5) * step, np.repeat(yz, m, axis=0)])
    back = np.empty(3, int)
    back[perm] = np.arange(3)
    return pts[:, back], step * h * h, int((counts % 2).sum())


def moments(p: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre of mass (3,) and sorted principal moments (3,) of point masses w (M,) at p (M, 3)."""
    com = (w[:, None] * p).sum(0) / w.sum()
    r = p - com
    inertia = np.eye(3) * (w * (r * r).sum(1)).sum() - (w[:, None, None] * r[:, :, None] * r[:, None, :]).sum(0)
    return com, np.sort(np.linalg.eigvalsh(inertia))


def model_mass(model: tuple, p: np.ndarray, vol: np.ndarray, surf: np.ndarray, mass: float
               ) -> tuple[np.ndarray, np.ndarray, str]:
    """Point masses of the real-object model: points (M', 3), masses (M',), the assumption in words.

    Args:
        p, vol: solid points and their volumes (`solid_points`). surf: (S, 3) area-uniform surface samples.
    """
    kind, ext = model[0], p.max(0) - p.min(0)
    ax = int(ext.argmax())
    bins = np.round((p[:, ax] - p[:, ax].min()) / 2e-3).astype(int)  # 2 mm slabs across the long axis
    area = np.bincount(bins, vol) / 2e-3  # (n_slabs,) cross-section area, m^2
    if kind == "shell":
        return surf, np.full(len(surf), mass / len(surf)), "thin uniform wall (mass on the surface)"
    if kind == "mixshell":
        a = model[1]
        return (np.vstack([surf, p]), np.concatenate([np.full(len(surf), a * mass / len(surf)),
                (1 - a) * mass * vol / vol.sum()]), f"{a:.0%} of the mass on the surface, the rest uniform")
    if kind == "split":
        _, sel, thr, rd, rl = model
        rel = area[bins] / np.median(area[area > 0])
        rho = np.where(rel < thr if sel == "thin" else rel > thr, rd, rl)
        w = rho * vol
        return p, w * mass / w.sum(), (f"slabs across the long axis {'thinner' if sel == 'thin' else 'thicker'} "
                                       f"than {thr} x the median are {rd:.0f} kg/m^3, the rest {rl:.0f}")
    if kind == "fill":
        _, wall, rho = model
        q = max(1, len(area) // 7)
        sign = 1 if area[:q].mean() >= area[-q:].mean() else -1  # liquid settles at the wide end (the base)
        order = np.argsort(sign * p[:, ax])
        full = np.cumsum(vol[order]) <= (mass - wall) / rho
        w = np.zeros(len(p))
        w[order[full]] = vol[order[full]]
        w *= (mass - wall) / w.sum()
        return (np.vstack([surf, p]), np.concatenate([np.full(len(surf), wall / len(surf)), w]),
                f"{wall * 1e3:.0f} g wall on the surface, liquid {rho:.0f} kg/m^3 settled at the wide end, "
                f"{full.mean():.0%} of the inside filled")
    raise ValueError(kind)


def mujoco_props(name: str, mass: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{legacy | exact | shell: (centre of mass (3,) m in the file frame, sorted principal moments (3,) kg m^2)}.
    legacy is MuJoCo's default mesh inertia and what the simulation uses (`object_sets`); it sums absolute
    tetrahedron volumes, so it is wrong for non-convex scans. exact is the uniform solid; shell what
    `objects.inertia: shell` simulates."""
    out = {}
    for kind in ("legacy", "exact", "shell"):
        spec = mujoco.MjSpec()
        mesh = spec.add_mesh(name="v", file=str(ROOT / ycb.MESH_DIR / name / "textured.obj"))
        mesh.inertia = getattr(mujoco.mjtMeshInertia, f"mjMESH_INERTIA_{kind.upper()}")
        spec.worldbody.add_body().add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="v", mass=mass)
        m = spec.compile()
        out[kind] = (m.body_ipos[1].copy(), np.sort(m.body_inertia[1]))
    return out


def gap(a: tuple, b: tuple) -> tuple[float, float]:
    """Centre-of-mass distance (mm) and largest principal-moment change (%) of a against b."""
    return round(float(np.linalg.norm(a[0] - b[0]) * 1e3), 1), round(float(np.abs(a[1] / b[1] - 1).max() * 100), 1)


def audit_one(name: str) -> dict:
    """One row of the audit: the real-object model against the simulated body (legacy) and the uniform solid."""
    mass, material, split = ycb.OBJECTS[name]
    kind, stiff, model, friction, guess = NOTES[name]
    verts, faces, _ = ycb.load_mesh(ROOT, name)
    ext = verts.max(0) - verts.min(0)
    p, vol, odd = solid_points(verts, faces)
    uniform = moments(p, mass * vol / vol.sum())
    mj = mujoco_props(name, mass)
    rho_impl = mass / vol.sum()
    sim_err = gap(mj["legacy"], uniform)  # the simulation's own error against the uniform solid
    row = {"object": name, "split": "zero-shot" if split == "heldout" else "train", "size_mm": sorted(
        np.round(ext * 1e3).astype(int).tolist(), reverse=True), "mass_kg": mass, "material": material,
        "kind": kind, "stiffness": stiff, "friction_parts": friction, "implied_density": round(rho_impl),
        "odd_rays": odd, "check_exact_vs_rays": gap(mj["exact"], uniform), "sim_vs_uniform": sim_err,
        "shell_vs_sim": gap(mj["shell"], mj["legacy"])}
    if model is None or (model == H and rho_impl > 0.5 * RHO[material]):
        if model == H or guess == (0.0, 0.0):  # the uniform solid is the real object: only the simulation's error
            real, basis = (0.0, 0.0), (f"computed: the scan's solid already has the walls (implied density "
                                       f"{rho_impl:.0f} kg/m^3)" if model == H else "estimate: uniform real object")
            row |= {"real_vs_uniform": real, "real_vs_sim": sim_err, "basis": basis}
        elif guess:
            row |= {"real_vs_uniform": guess, "basis": "estimate (real vs uniform); simulation offset computed",
                    "real_vs_sim": (round(float(np.hypot(guess[0], sim_err[0])), 1), guess[1] + sim_err[1])}
        else:
            row |= {"real_vs_uniform": None, "real_vs_sim": None, "basis": "not applicable (not a rigid body)"}
    else:
        surf = ycb.sample_mesh(verts, faces, 40_000, np.random.default_rng(0))[:, :3].astype(float)
        pm, w, why = model_mass(model, p, vol, surf, mass)
        real = moments(pm, w)
        row |= {"real_vs_uniform": gap(real, uniform), "real_vs_sim": gap(real, mj["legacy"]),
                "basis": f"computed under assumption: {why}"}
    ratio = rho_impl / RHO[material]
    row["mass_flag"] = bool(name in ycb.MASS_NOTE and not 0.3 < ratio < 1.5)  # an estimated mass the scan rejects
    row["severity"] = round(severity(row), 2)
    return row


def severity(r: dict) -> float:
    """Heuristic ranking of the real object against the simulated body: centre-of-mass error beyond the +-4 mm
    randomisation (per 4 mm), inertia error (per 50 %, at most 4), a differently rubbing part (0.5), compliance
    (compliant 0.5, articulated 1, soft 1.5, deformable 3), an estimated mass the scan rejects (1.5)."""
    com, inertia = r["real_vs_sim"] or (0.0, 0.0)
    stiff = {"rigid": 0, "compliant": 0.5, "articulated": 1, "soft": 1.5, "deformable": 3}[r["stiffness"]]
    rub = 0.0 if r["friction_parts"].startswith("uniform") else 0.5
    return (max(0.0, com - RANDOM_COM_MM) / RANDOM_COM_MM + min(abs(inertia), 200) / 50 + rub + stiff
            + 1.5 * r["mass_flag"])


def markdown(rows: list[dict]) -> str:
    """Compact table, most severe first. CoM / inertia: mm / % of the real-object model against the simulated body;
    in brackets the simulated body against the uniform solid of the scan (MuJoCo's legacy mesh inertia)."""
    head = ("| object | split | size mm | mass kg | kind | stiffness | CoM err mm (sim) | inertia err % (sim) | "
            "basis | friction parts | severity |\n" + "|---" * 11 + "|\n")
    fmt = lambda v, i: "n/a" if v is None else f"{v[i]:g}"  # noqa: E731
    return head + "".join(
        f"| {r['object']} | {r['split']} | {'x'.join(map(str, r['size_mm']))} | {r['mass_kg']:g}"
        f"{' (mass?)' if r['mass_flag'] else ''} | {r['kind']} | {r['stiffness']} | {fmt(r['real_vs_sim'], 0)} "
        f"({r['sim_vs_uniform'][0]:g}) | {fmt(r['real_vs_sim'], 1)} ({r['sim_vs_uniform'][1]:g}) | "
        f"{r['basis'].split(' (')[0].split(':')[0]} | {r['friction_parts']} | {r['severity']} |\n" for r in rows)


def main(out: Path) -> None:
    rows = sorted((audit_one(n) for n in ycb.OBJECTS), key=lambda r: -r["severity"])
    big = [r["object"] for r in rows if r["real_vs_sim"] and r["real_vs_sim"][0] > RANDOM_COM_MM]
    sim = [r["object"] for r in rows if r["sim_vs_uniform"][0] > RANDOM_COM_MM]
    summary = {"objects": len(rows), "com_err_above_4mm": len(big), "com_err_above_4mm_objects": big,
               "sim_com_off_uniform_above_4mm": len(sim), "sim_com_off_uniform_above_4mm_objects": sim,
               "computed": sum(r["basis"].startswith("computed") for r in rows)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    (out / "audit.md").write_text(markdown(rows) + f"\n{json.dumps(summary)}\n")
    print(markdown(rows[:15]), summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
