"""Which objects each world holds in the slot model (`scene.build_scene(slots=K)`), and the per-world model fields
that put them there.

A worker draws V object sets of K objects (`objects.n_sets`, seeded by the env seed = run seed + worker rank, so
workers differ): concatenated random permutations of the split, cut into sets, so every object appears in some set
and coverage is even. World i holds set i mod V for the whole run; its episodes draw 3-8 of those K objects. The
fields of each object (mesh ids, geom frames and bounds, mass, inertia, inverse weights) come from compiling the
object alone in a one-body model with the slot layout (MuJoCo computes them as in the full model); `world_fields`
stacks them per world for `sim.set_model` (MuJoCo Warp batches these fields per world; CPU MuJoCo keeps one model
per world). Objects with fewer collision pieces than the slot holds are padded with `null` geoms. GSO objects with
`objects.softness` on also carry their pieces' solref / solimp (`SOFT_FIELDS`).
"""

from pathlib import Path

import mujoco
import numpy as np

from tacfind.envs.objects import LibObject
from tacfind.envs.scene import MAX_HULLS, NULL_MESH, add_null_mesh, add_object, add_object_assets

BODY_FIELDS = ("body_mass", "body_subtreemass", "body_inertia", "body_ipos", "body_iquat", "body_invweight0")
GEOM_FIELDS = ("geom_dataid", "geom_pos", "geom_quat", "geom_size", "geom_aabb", "geom_rbound", "geom_friction")
SLOT_FIELDS = (*BODY_FIELDS, *GEOM_FIELDS, "dof_invweight0")
SOFT_FIELDS = ("geom_solref", "geom_solimp")  # GSO softness on: per-piece contact softness
GEOMS_PER_SLOT = 1 + MAX_HULLS  # visual + hulls (YCB); `slot_geoms` gives a model's own count


def slot_geoms(base: mujoco.MjModel) -> int:
    """Geoms per slot body of a slot model (visual + collision pieces)."""
    return int(base.body_geomnum[base.body("obj0").id])


def draw_sets(n_objects: int, k: int, n_sets: int, seed: int) -> np.ndarray:
    """(n_sets, k) object indices: seeded permutations of range(n_objects) consumed in order, each set skipping (and
    deferring) an object it already holds; every object is in some set when n_sets * k >= n_objects."""
    assert k <= n_objects
    rng, queue, sets = np.random.default_rng(seed), [], []
    for _ in range(n_sets):
        cur = []
        while len(cur) < k:
            pick = next((i for i, o in enumerate(queue) if o not in cur), None)
            if pick is None:  # the queue is empty or holds only objects of this set: the next permutation
                queue += [int(o) for o in rng.permutation(n_objects)]
            else:
                cur.append(queue.pop(pick))
        sets.append(cur)
    return np.array(sets)


_ROWS = {}  # compiled once per process and object list (the env tests build many envs)


def object_rows(root: Path, objects: list[LibObject], base: mujoco.MjModel,
                inertia: str = "legacy") -> dict[str, np.ndarray]:
    """Field rows of every object in slot layout: {field: (n_objects, rows, ...)}; rows = 1 body, `slot_geoms(base)`
    geoms or 6 dofs. Mesh ids refer to `base` (any model of the same object list); an unused hull sits at the first
    hull's centre (inside that hull).

    Args:
        inertia: MuJoCo's mesh inertia of the visual scan, which carries the object's mass. "legacy" (MuJoCo's
            default, as trained): sums absolute tetrahedron volumes, so for a non-convex scan its centre of mass and
            inertia are off the uniform solid's (`diagnostics/physics_audit.py`); "exact": the uniform solid;
            "shell": a thin uniform shell on the surface, same mass (a hollow object). Geometry rows stay the legacy
            compile's (the base model's mesh vertices are centred in its frames); a render model painted with other
            rows draws the visual mesh in their inertial frame, a few mm off the collision hulls. GSO objects have
            an explicit inertial: `inertia` does not apply.
    """
    n = slot_geoms(base)
    key = (str(root), tuple((o.family, o.mass) for o in objects), inertia, n)  # masses: `objects.mass_fix`
    if key not in _ROWS:
        _ROWS[key] = _compile_rows(root, objects, base, inertia, n)
    return _ROWS[key]


def _one_body(root: Path, obj: LibObject, inertia: str, n_geoms: int) -> mujoco.MjModel:
    spec = mujoco.MjSpec()
    add_null_mesh(spec)
    add_object_assets(spec, "o", obj, root, False)
    if not obj.body:
        spec.mesh("o_visual").inertia = getattr(mujoco.mjtMeshInertia, f"mjMESH_INERTIA_{inertia.upper()}")
    add_object(spec, 0, obj, root, False, "o", n_geoms - 1)
    return spec.compile()


def _compile_rows(root: Path, objects: list[LibObject], base: mujoco.MjModel, inertia: str,
                  n: int) -> dict[str, np.ndarray]:
    assert inertia in ("legacy", "exact", "shell"), inertia
    soft = any(o.body is not None and o.body.solref is not None for o in objects)
    out = {f: [] for f in SLOT_FIELDS + (SOFT_FIELDS if soft else ())}
    for o, obj in enumerate(objects):
        m = _one_body(root, obj, "legacy", n)
        mi = _one_body(root, obj, inertia, n) if inertia != "legacy" and not obj.body else m  # body, dof fields
        geoms = slice(m.body_geomadr[1], m.body_geomadr[1] + n)
        names = [m.mesh(int(i)).name for i in m.geom_dataid[geoms]]
        dataid = [base.mesh(NULL_MESH if n == NULL_MESH else f"lib{o}{n[1:]}").id for n in names]
        null = np.array([n == NULL_MESH for n in names])
        null[0] = False  # the visual geom keeps its place (a GSO object without its scan file shows nothing there)
        pos = m.geom_pos[geoms].copy()
        pos[null] += pos[1]  # inside hull 0 (a convex hull contains its centroid): never touched from outside
        for f in out:
            v = (getattr(mi, f)[1:2] if f.startswith("body") else pos if f == "geom_pos" else dataid if
                 f == "geom_dataid" else getattr(m, f)[geoms] if f.startswith("geom") else mi.dof_invweight0[:6])
            out[f].append(np.array(v))
    return {f: np.stack(v) for f, v in out.items()}


def world_fields(base: mujoco.MjModel, rows: dict, world_objects: np.ndarray) -> dict[str, np.ndarray]:
    """Per-world model fields {field: (N, ...)} for worlds holding `world_objects` (N, K) (object indices) in the
    slot bodies obj0..obj{K-1} of `base`."""
    n, k = world_objects.shape
    out, n_geom = {f: np.repeat(getattr(base, f)[None], n, 0) for f in rows}, slot_geoms(base)
    for j in range(k):
        body = base.body(f"obj{j}").id
        g0, d0 = base.body_geomadr[body], base.jnt_dofadr[base.body_jntadr[body]]
        o = world_objects[:, j]
        for f in rows:
            lo, size = (body, 1) if f.startswith("body") else (g0, n_geom) if f.startswith("geom") else (d0, 6)
            out[f][:, lo:lo + size] = rows[f][o]
    return out


PAINT_FIELDS = ("geom_dataid", "geom_pos", "geom_quat", "geom_size", "geom_aabb", "geom_rbound", "body_ipos",
                "body_iquat")


def paint(model: mujoco.MjModel, fields: dict, i: int, names: tuple = PAINT_FIELDS) -> None:
    """Show world i's objects in a CPU model (rendering): copy its geometry fields into `model`. The body's inertial
    frame is needed too: the visual geom carries the mass, so MuJoCo places it in that frame (geom_sameframe), not by
    its geom_pos / geom_quat. Visual materials follow the meshes: a textured model names them `lib{o}_mat` like the
    meshes `lib{o}_visual`."""
    for f in names:  # a render model may have extra geoms / bodies after these (field view: table legs)
        getattr(model, f)[:len(fields[f][i])] = fields[f][i]
    if model.nmat:
        for g in range(model.ngeom):
            name = model.mesh(int(model.geom_dataid[g])).name if model.geom_dataid[g] >= 0 else ""
            if name.startswith("lib") and name.endswith("_visual"):
                model.geom_matid[g] = model.material(name[:-len("_visual")] + "_mat").id
