"""MuJoCo model of one GSO object (`tacfind.assets.build`): `object.xml` with the visual scan, one collision geom per
CoACD piece (vertices inline, so the collision model needs no side file) carrying its part's friction and contact
softness, and an explicit inertial from `tacfind.assets.mass`. `check` compiles it, compares the compiled body with
the computed mass properties and drops it on a plane for a rest test.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

VISUAL = ("visual.obj", "texture.png")    # side files of the visual geom, next to object.xml
PALETTE = [(0.90, 0.35, 0.20), (0.20, 0.50, 0.85), (0.30, 0.70, 0.30), (0.85, 0.70, 0.15), (0.55, 0.35, 0.75)]


def fmt(x) -> str:
    """Space-separated numbers, 6 significant digits."""
    return " ".join(f"{float(v):.6g}" for v in np.ravel(x))


def write_mjcf(path: Path, name: str, pieces: list[tuple], piece_part: np.ndarray, contacts: list[dict],
               part_names: list[str], mass: float, com: np.ndarray, inertia: np.ndarray, visual: bool = True) -> None:
    """Write `object.xml`.

    Args:
        path: the file to write; the visual side files `VISUAL` are expected next to it.
        pieces: [(vertices (k, 3) m, triangles)] convex collision pieces, mesh frame.
        piece_part: (P,) part index of each piece.
        contacts: per part, `materials.contact` attributes (friction, solref, solimp).
        part_names: per part, used in geom names.
        mass, com, inertia: kg, (3,) m, (3, 3) kg m^2 about the CoM.
        visual: include the textured visual geom.
    """
    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="false")
    asset = ET.SubElement(root, "asset")
    if visual:
        ET.SubElement(asset, "texture", name="scan", type="2d", file=VISUAL[1])
        ET.SubElement(asset, "material", name="scan", texture="scan")
        ET.SubElement(asset, "mesh", name="visual", file=VISUAL[0])
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name=name)
    ET.SubElement(body, "freejoint", name=name)
    i = inertia
    ET.SubElement(body, "inertial", pos=fmt(com), mass=f"{mass:.6g}",
                  fullinertia=fmt([i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]))
    if visual:
        ET.SubElement(body, "geom", name="visual", type="mesh", mesh="visual", material="scan", contype="0",
                      conaffinity="0", group="0")
    for k, ((v, _), p) in enumerate(zip(pieces, piece_part)):
        ET.SubElement(asset, "mesh", name=f"piece{k}", vertex=fmt(v))
        c = contacts[p]
        ET.SubElement(body, "geom", name=f"piece{k}_{part_names[p]}", type="mesh", mesh=f"piece{k}", group="3",
                      condim="6", priority="1", friction=fmt(c["friction"]), solref=fmt(c["solref"]),
                      solimp=fmt(c["solimp"]), rgba=fmt([*PALETTE[p % len(PALETTE)], 1]))
    ET.indent(root)
    path.write_text(ET.tostring(root, encoding="unicode") + "\n")


def compiled_inertia(m: mujoco.MjModel, body: int = 1) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, CoM (body frame) and full inertia (3, 3) about the CoM of a compiled body."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, m.body_iquat[body])
    rot = rot.reshape(3, 3)
    return float(m.body_mass[body]), m.body_ipos[body].copy(), rot @ np.diag(m.body_inertia[body]) @ rot.T


def collision_meshes(m: mujoco.MjModel, body: int = 1) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(vertices (k, 3) in the body frame, triangles)] of the body's colliding mesh geoms as MuJoCo compiled them
    (its own convex hull of each piece; mesh vertices live in the mesh's centred frame, the geom pose undoes that)."""
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == body and m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh, rot = m.geom_dataid[g], np.zeros(9)
            mujoco.mju_quat2Mat(rot, m.geom_quat[g])
            v = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            f = m.mesh_face[m.mesh_faceadr[mesh]:m.mesh_faceadr[mesh] + m.mesh_facenum[mesh]]
            out.append((v @ rot.reshape(3, 3).T + m.geom_pos[g], f.copy()))
    return out


def body_vertices(m: mujoco.MjModel, body: int = 1) -> np.ndarray:
    """(k, 3) vertices of the body's colliding mesh geoms in the body frame."""
    return np.concatenate([v for v, _ in collision_meshes(m, body)])


def rest_test(spec: mujoco.MjSpec, seconds: float = 2.0, drop: float = 0.002) -> dict:
    """Drop the object (scan pose, lowest collision vertex `drop` m above a plane) and simulate `seconds` with the
    scene's solver settings (2 ms step, implicitfast, elliptic cones, impratio 10).

    Returns:
        {finite, speed m/s and spin rad/s at the end, tilt deg (final vs scan pose), penetration_mm (deepest
        contact over the last second), sink_mm (final lowest collision vertex below the plane, positive = sunk)}.
    """
    spec.worldbody.add_geom(name="plane", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1],
                            friction=[0.4, 0.005, 1e-4])  # the table's wood friction; object geoms have priority
    spec.option.timestep, spec.option.impratio = 0.002, 10.0
    spec.option.integrator, spec.option.cone = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC
    m = spec.compile()
    d = mujoco.MjData(m)
    verts = body_vertices(m)
    d.qpos[2] = drop - verts[:, 2].min()
    steps, deepest = int(round(seconds / m.opt.timestep)), 0.0
    for s in range(steps):
        mujoco.mj_step(m, d)
        if s >= steps - int(1 / m.opt.timestep) and d.ncon:
            deepest = max(deepest, -float(d.contact.dist[:d.ncon].min()))
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, d.qpos[3:7])
    low = (verts @ rot.reshape(3, 3).T + d.qpos[:3])[:, 2].min()
    tilt = np.degrees(2 * np.arccos(np.clip(abs(d.qpos[3]), 0, 1)))
    return {"finite": bool(np.isfinite(d.qpos).all()), "speed": float(np.linalg.norm(d.qvel[:3])),
            "spin": float(np.linalg.norm(d.qvel[3:6])), "tilt_deg": float(tilt), "penetration_mm": 1e3 * deepest,
            "sink_mm": -1e3 * float(low)}


def load_spec(path: Path) -> mujoco.MjSpec:
    """The object's spec; the visual geom and its assets are dropped when its side files `VISUAL` are missing."""
    spec = mujoco.MjSpec.from_file(str(path))
    if not all((path.parent / f).is_file() for f in VISUAL):
        for el in [spec.geom("visual"), spec.mesh("visual"), spec.material("scan"), spec.texture("scan")]:
            if el is not None:
                spec.delete(el)
    return spec


def load(path: Path) -> mujoco.MjModel:
    """The compiled object model (see `load_spec`)."""
    return load_spec(path).compile()


def check(path: Path, mass: float, com: np.ndarray, inertia: np.ndarray, rigid: bool = False) -> dict:
    """Compile `path` (the visual geom is dropped when its side files are missing), compare the compiled inertial
    with the computed one, and run `rest_test`; `rigid` first sets every collision geom to the rigid contact end
    (solref 0.004 s, solimp width 1 mm).

    Returns:
        {mass_err, com_err_mm, inertia_err (relative Frobenius), **rest_test}.
    """
    spec = load_spec(path)
    if rigid:
        for g in spec.geoms:
            if g.name.startswith("piece"):
                g.solref, g.solimp = [0.004, 1.0], [0.9, 0.95, 0.001, 0.5, 2.0]
    m_, c_, i_ = compiled_inertia(spec.compile())
    return {"mass_err": abs(m_ - mass) / mass, "com_err_mm": 1e3 * float(np.linalg.norm(c_ - com)),
            "inertia_err": float(np.linalg.norm(i_ - inertia) / np.linalg.norm(inertia)), **rest_test(spec)}
