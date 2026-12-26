"""Build the MuJoCo scene: the robot (`env.robot`; here UR10e + Sharpa Wave hand) at the long edge of a table, plus
object bodies.

Two layouts. Plain (`slots=None`): every given object is its own free body `obj{j}` (single-object checks, the
gallery). Slot model (`slots=K`, the env): K free bodies `obj0..obj{K-1}` and the meshes of every library object as
assets; each slot body has one visual geom and as many collision geoms as the library's largest decomposition
(`MAX_HULLS` for YCB, up to 64 GSO pieces; unused ones point to a tiny `null` mesh hidden inside the first hull),
so any object fits any slot and each world gets its own objects through per-world model fields (`object_sets.py`).
Bodies not on the table wait at parking spots far from the robot, their
weight cancelled by an applied force (set by `BinEnv`), so they never touch anything and add no constraints.
"""

import re
from itertools import combinations
from pathlib import Path

import mujoco
import numpy as np

from tacfind.envs import ycb
from tacfind.envs.objects import LibObject, prism_vertices, volume
from tacfind.envs.proprio import cap_torque

ARM_XML = "mujoco_menagerie/universal_robots_ur10e/ur10e.xml"
HAND_XML = "sharpa/wave_01/right_sharpa_wave/right_sharpa_wave_with_flange.xml"
HAND = "hand/"  # name prefix of every hand element
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
# Collision bitmasks (contact iff contype_a & conaffinity_b or contype_b & conaffinity_a): robot-robot contacts are
# off (saves the costly finger mesh-mesh tests; `hand.self_contact` adds those between different fingers as explicit
# pairs), everything else collides.
ROBOT, STATIC, OBJECT, HULL_HOLDER = 1, 2, 4, 8
GEOM_TYPE = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    "prism": mujoco.mjtGeom.mjGEOM_MESH,
}
# Real Sharpa Wave joint torque limits, N m, by joint-name pattern (first match wins). With the official MJCF gains a
# pressed fingertip gives way at a few N, while the real hand presses up to ~20 N (`finger_gains: torque_limit`).
TORQUE_LIMIT = (("thumb_CMC", 5.0), ("thumb_MCP_FE", 2.8), ("thumb_MCP_AA", 2.6), ("pinky_CMC", 0.5), ("MCP_FE", 2.15),
                ("MCP_AA", 2.0), ("_(PIP|IP)$", 1.06), ("_DIP$", 0.21))
MAX_HULLS = 5  # CoACD hulls per YCB object (at most; see ycb.py)
# GSO pieces rank above the hand (2): a finger-object contact takes the piece's friction (its material's coefficient
# against a rubber-like fingertip), condim and solref / solimp, by MuJoCo's rule that the higher-priority geom's contact
# parameters are used (MuJoCo docs, Modeling > Contact parameters; mujoco_warp collision_core.contact_material_params).
GSO_PRIORITY = 3
FINGER_LINKS = ("PP", "MP", "DP", "elastomer")  # collision geoms of a finger beyond its base joint; the thumb has no MP
NULL_MESH = "null"  # 1 mm tetrahedron for the unused hull geoms of a slot
RGBA = ((0.85, 0.35, 0.25, 1), (0.25, 0.55, 0.85, 1), (0.95, 0.75, 0.2, 1), (0.6, 0.4, 0.8, 1), (0.9, 0.5, 0.7, 1))


def torque_limit(joint: str) -> float:
    """Real Sharpa Wave torque limit of a hand joint (`TORQUE_LIMIT`, first pattern match), N m."""
    return next(v for pattern, v in TORQUE_LIMIT if re.search(pattern, joint))


def park_position(j: int) -> np.ndarray:
    """Parking spot (3,) of object body j, base frame, m: a grid 2 m up and 3 m behind the robot, 0.3 m apart."""
    return np.array([3.0 + 0.3 * (j % 10), 0.3 * (j // 10), 2.0])


def hand_spec(cfg, root: Path) -> mujoco.MjSpec:
    """Sharpa Wave right hand (flange variant) with `flange` and `tcp` sites and the configured finger gains.

    `finger_gains: mjcf` keeps the official position gains; `torque_limit` sets kp = limit / 0.01 rad and
    forcerange = +-limit per joint (TORQUE_LIMIT); the MJCF dampratio stays, so damping scales with sqrt(kp).
    `hand_force_cap` (a fraction, e.g. 0.8): every hand actuator's force range is +-cap x its real limit (the MJCF has
    no force range: the servos' kp x `max_lead` reached up to 1.7x the real limit, at the DIP joints).
    """
    hand = mujoco.MjSpec.from_file(str(root / HAND_XML))
    hand_root = hand.worldbody.first_body()
    hand_root.add_site(name="flange", group=4)
    hand_root.add_site(name="tcp", pos=[0.03, 0.0, 0.16], group=4)  # in front of the palm, between the fingertips
    if cfg.finger_gains == "torque_limit":
        for act in hand.actuators:
            limit = torque_limit(act.target)
            act.gainprm[0], act.biasprm[1] = limit / 0.01, -limit / 0.01  # biasprm[2] keeps the dampratio
            act.forcelimited, act.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-limit, limit]
    else:
        assert cfg.finger_gains == "mjcf", cfg.finger_gains
    if cap := getattr(cfg, "hand_force_cap", None):
        for act in hand.actuators:
            limit = cap * torque_limit(act.target)
            act.forcelimited, act.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-limit, limit]
    if getattr(cfg, "finger_torque_cap", None):  # hard limit: servo torque <= cap x URDF effort, within hand_force_cap
        cap_torque(hand, cfg.finger_torque_cap)
    return hand


def robot_spec(cfg, root: Path) -> mujoco.MjSpec:
    """UR10e with the Sharpa Wave on its flange, ideal gravity compensation and a flange F/T sensor."""
    arm = mujoco.MjSpec.from_file(str(root / ARM_XML))
    hand = hand_spec(cfg, root)
    site = arm.site("attachment_site")
    site.quat = _quat_mul(np.asarray(site.quat, float), np.asarray(cfg.hand_mount_quat, float))
    arm.attach(hand, site=site, prefix=HAND)
    for body in arm.bodies:
        body.gravcomp = 1.0  # ideal gravity compensation, as the UR and Sharpa controllers do on the real robot
    for geom in arm.geoms:
        if geom.contype or geom.conaffinity:  # priority 2: finger contacts keep the Sharpa pad parameters
            geom.contype, geom.conaffinity, geom.priority = ROBOT, STATIC | OBJECT, 2
    for kind in ("force", "torque"):
        arm.add_sensor(name=f"flange_{kind}", type=getattr(mujoco.mjtSensor, f"mjSENS_{kind.upper()}"),
                       objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{HAND}flange")
    if getattr(cfg.hand, "self_contact", False):
        add_finger_pairs(arm, cfg)
    for key in arm.keys:  # the menagerie keyframe does not cover the objects added later
        arm.delete(key)
    return arm


def add_finger_pairs(spec: mujoco.MjSpec, cfg) -> None:
    """Contacts between the links of different fingers, as stiff as the rigid contacts: without them freely moving
    fingers pass through each other (v36b: more than 5 mm deep in half of the steps). Straight or jointly flexed
    fingers do not touch, so a rest pose gets no force."""
    links = {f: [f"{HAND}right_{f}_{x}" for x in FINGER_LINKS if (f, x) != ("thumb", "MP")] for f in FINGERS}
    for a, b in combinations(FINGERS, 2):
        for g1 in links[a]:
            for g2 in links[b]:
                spec.add_pair(geomname1=g1, geomname2=g2, condim=3, friction=[0.8, 0.8, 0.005, 0.0001, 0.0001],
                              solref=[cfg.contact_stiff.rigid, 1.0])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two (w, x, y, z) quaternions."""
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def add_table(spec: mujoco.MjSpec, cfg, field: bool = False) -> None:
    """Table (top at `table.top_z`, a long edge at the robot base) and a floor plane for objects that fall off.
    `field` (render-only, `field.py`): a checker floor in geom group 4 (the arm's visuals use group 2), table legs,
    shadow-casting lights."""
    t, world = cfg.table, spec.worldbody
    sx, sy = np.asarray(t.size) / 2
    kw = dict(contype=STATIC, conaffinity=OBJECT, friction=[t.friction, 0.005, 0.0001])  # objects win, see add_object
    half = getattr(t, "thickness", 0.04) / 2
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, half],
                   pos=[t.edge_x - sx, 0.0, t.top_z - half], rgba=[0.62, 0.5, 0.38, 1], **kw)
    floor = world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, cfg.floor_z],
                           rgba=[0.25, 0.25, 0.27, 1], **kw)
    cx, cy = cfg.zone.center
    world.add_light(pos=[cx, cy, 2.0], dir=[0, 0, -1], diffuse=[0.5, 0.5, 0.5], castshadow=field)
    world.add_light(pos=[cx - 1.0, cy + 1.0, 1.5], dir=[0.6, -0.6, -0.5], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    if field:
        spec.add_texture(name="checker", type=mujoco.mjtTexture.mjTEXTURE_2D, width=512, height=512,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.32, 0.34, 0.38], rgb2=[0.22, 0.24, 0.27])
        mat = spec.add_material(name="checker", texrepeat=[1, 1], texuniform=True)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "checker"
        floor.material, floor.rgba, floor.group = "checker", [1, 1, 1, 1], 4
        spec.visual.quality.shadowsize = 8192  # one shadow map spans the whole field


def add_table_legs(spec: mujoco.MjSpec, cfg) -> None:
    """Table legs that nothing touches (field view; G1 scene: the table stands on the floor), on a fixed body added last: MuJoCo orders geoms by body (world body
    first), so this keeps every other geom at its physics-model index (the per-world fields are indexed by it)."""
    t, body = cfg.table, spec.worldbody.add_body(name="table_legs")
    sx, sy = np.asarray(t.size) / 2
    leg = (t.top_z - getattr(t, "thickness", 0.04) - cfg.floor_z) / 2
    for dx in (0.05, 2 * sx - 0.05):
        for dy in (-sy + 0.05, sy - 0.05):
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, leg], contype=0, conaffinity=0,
                          pos=[t.edge_x - dx, dy, cfg.floor_z + leg], rgba=[0.45, 0.36, 0.27, 1])


def n_pieces(obj: LibObject, root: Path) -> int:
    """Collision hulls (YCB) or pieces (GSO) of a mesh object."""
    return len(obj.body.pieces) if obj.body else len(list((root / ycb.MESH_DIR / obj.mesh).glob(
        "textured_coacd_*.stl")))


def add_object_assets(spec: mujoco.MjSpec, key: str, obj: LibObject, root: Path, textured: bool) -> int:
    """Meshes `{key}_visual`, `{key}_hull{k}` (and texture / material `{key}_mat`) of a YCB or GSO object (a GSO
    object without its scan file gets no visual mesh); returns the number of hulls."""
    if obj.body:
        b = obj.body
        if b.visual:
            spec.add_mesh(name=f"{key}_visual", file=b.visual)
        if textured and b.texture:
            spec.add_texture(name=f"{key}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=b.texture)
            mat = spec.add_material(name=f"{key}_mat")
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{key}_tex"
        for k, v in enumerate(b.pieces):
            spec.add_mesh(name=f"{key}_hull{k}", uservert=v.ravel().tolist())
        return len(b.pieces)
    d = root / ycb.MESH_DIR / obj.mesh
    spec.add_mesh(name=f"{key}_visual", file=str(d / "textured.obj"))
    if textured:
        spec.add_texture(name=f"{key}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(d / "texture_map.png"))
        mat = spec.add_material(name=f"{key}_mat")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{key}_tex"
    hulls = sorted(d.glob("textured_coacd_*.stl"))
    for k, hull in enumerate(hulls):
        spec.add_mesh(name=f"{key}_hull{k}", file=str(hull))
    return len(hulls)


def add_object(spec: mujoco.MjSpec, j: int, obj: LibObject, root: Path, textured: bool, key: str | None = None,
               n_hulls: int | None = None) -> None:
    """Library object as free body `obj{j}` at its parking spot, with its measured mass.

    Contact parameters: object geoms have priority 1 over the table and floor (0), so the object's material friction
    decides object-table and object-object contacts; the hand's geoms have priority 2, so finger contacts use the
    Sharpa MJCF pad parameters. condim 6 (torsional + rolling friction) lets round objects come to rest instead of
    rocking and spinning for seconds. Inertia and centre of mass: a uniform-density solid of the visual scan (YCB) or
    of the primitives (procedural), scaled to the object's mass.

    Args:
        key: mesh name prefix of assets already added (`add_object_assets`); None adds them as `obj{j}`.
        n_hulls: collision geoms of the body; hulls beyond the object's own use the `null` mesh (slot model).
    """
    body = spec.worldbody.add_body(name=f"obj{j}", pos=park_position(j))
    body.add_freejoint(name=f"obj{j}")
    if obj.body:
        add_gso_geoms(spec, body, j, obj, root, textured, key, n_hulls)
        return
    col = dict(contype=OBJECT, conaffinity=ROBOT | STATIC | OBJECT, condim=6, priority=1,
               friction=[obj.friction, 0.01, 0.002])
    if obj.mesh:
        own = add_object_assets(spec, f"obj{j}", obj, root, textured) if key is None else len(
            list((root / ycb.MESH_DIR / obj.mesh).glob("textured_coacd_*.stl")))
        key = key or f"obj{j}"
        vis = body.add_geom(name=f"obj{j}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{key}_visual",
                            mass=obj.mass, contype=0, conaffinity=0, group=0, rgba=[0.8, 0.8, 0.8, 1])
        if textured:
            vis.material, vis.rgba = f"{key}_mat", [1, 1, 1, 1]
        for k in range(n_hulls or own):
            body.add_geom(name=f"obj{j}_{k}", type=mujoco.mjtGeom.mjGEOM_MESH,
                          meshname=f"{key}_hull{k}" if k < own else NULL_MESH, density=0.0, group=3,
                          rgba=RGBA[j % len(RGBA)], **col)
        return
    density = obj.mass / sum(volume(p) for p in obj.parts)
    for k, part in enumerate(obj.parts):
        kw = dict(type=GEOM_TYPE[part.kind], pos=part.pos, density=density, rgba=RGBA[j % len(RGBA)], **col)
        if part.kind == "prism":
            v = prism_vertices(part.size[0])
            verts = np.vstack([np.column_stack([v, np.full(3, z)]) for z in (-part.size[1], part.size[1])])
            spec.add_mesh(name=f"prism{j}_{k}", uservert=verts.ravel().tolist())
            body.add_geom(name=f"obj{j}_{k}", meshname=f"prism{j}_{k}", **kw)
        else:
            body.add_geom(name=f"obj{j}_{k}", size=list(part.size) + [0] * (3 - len(part.size)), **kw)


def add_gso_geoms(spec: mujoco.MjSpec, body, j: int, obj: LibObject, root: Path, textured: bool, key: str | None,
                  n_hulls: int | None) -> None:
    """A GSO object in body `obj{j}`: the explicit inertial, a massless visual geom (the scan, or the `null` mesh
    when the scan file is absent) and one collision geom per piece with that piece's contact values (`n_hulls` geoms
    in the slot model, the extra ones on the `null` mesh). See `add_object` for the arguments."""
    b = obj.body
    body.mass, body.ipos, body.fullinertia, body.explicitinertial = b.mass, b.com, b.inertia, True
    own = add_object_assets(spec, f"obj{j}", obj, root, textured) if key is None else len(b.pieces)
    key = key or f"obj{j}"
    vis = body.add_geom(name=f"obj{j}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, pos=-b.offset,
                        meshname=f"{key}_visual" if b.visual else NULL_MESH, density=0.0, contype=0, conaffinity=0,
                        group=0, rgba=[0.8, 0.8, 0.8, 1])
    if textured and b.texture:
        vis.material, vis.rgba = f"{key}_mat", [1, 1, 1, 1]
    for k in range(n_hulls or own):
        p = min(k, own - 1)  # an unused slot geom copies the last piece's values (it never touches anything)
        body.add_geom(name=f"obj{j}_{k}", type=mujoco.mjtGeom.mjGEOM_MESH, density=0.0, group=3,
                      meshname=f"{key}_hull{k}" if k < own else NULL_MESH, rgba=RGBA[j % len(RGBA)],
                      contype=OBJECT, conaffinity=ROBOT | STATIC | OBJECT, condim=6, priority=GSO_PRIORITY,
                      friction=b.friction[p].tolist())


def add_null_mesh(spec: mujoco.MjSpec) -> None:
    """The 1 mm tetrahedron of unused hull geoms."""
    spec.add_mesh(name=NULL_MESH, uservert=[0, 0, 0, 1e-3, 0, 0, 0, 1e-3, 0, 0, 0, 1e-3])


def build_scene(cfg, root: Path, objects: list[LibObject], textured: bool = False,
                slots: int | None = None, field: bool = False, hull_holders: bool = True) -> mujoco.MjModel:
    """Compile the scene model.

    Args:
        cfg: `env` config node.
        root: directory holding the fetched assets (`third_party/`).
        objects: plain layout: object j becomes free body `obj{j}`. Slot model: the library whose meshes are assets
            (`lib{o}_*`); slot body j starts with object j mod len(objects) (per-world fields replace it).
        textured: add the YCB textures (render-only model: same bodies, joints and geoms, so a physics qpos fits it).
        slots: K slot bodies (YCB or GSO objects), or None for the plain layout.
        field: render-only extras of the many-robot field view (`add_table`; offscreen buffer `render.field.size`).
        hull_holders: slot model: keep every library hull's convex-hull data (False only to show the old fault).

    Returns:
        The compiled model: robot joints first (arm, hand), then one free joint per object body.
    """
    from tacfind.robots.description import robot_of  # it imports this module
    robot = robot_of(cfg)
    spec = robot.spec(cfg, root)
    spec.option.timestep = cfg.timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC  # elliptic cones + high impratio: grasps slip less
    spec.option.impratio = 10.0
    spec.visual.global_.offwidth, spec.visual.global_.offheight = cfg.render.field.size if field else (
        cfg.render.width, cfg.render.height)
    add_table(spec, cfg, field)
    if slots is None:
        if any(o.body for o in objects):
            add_null_mesh(spec)
        for j, obj in enumerate(objects):
            add_object(spec, j, obj, root, textured)
        return contact_preset(spec.compile(), cfg, robot.pads)
    assert all(o.mesh or o.body for o in objects), "the slot model needs mesh (YCB or GSO) objects"
    add_null_mesh(spec)
    for o, obj in enumerate(objects):
        add_object_assets(spec, f"lib{o}", obj, root, textured)
    hulls = slot_hulls(objects, root)
    for j in range(slots):
        add_object(spec, j, objects[j % len(objects)], root, textured, f"lib{j % len(objects)}", hulls)
    # MuJoCo builds a mesh's convex-hull data (graph, polygons) only for meshes that a colliding geom uses; without it
    # a mesh swapped into a slot collides with one point and the wrong depth (objects sank ~5 mm into the table and
    # more under the hand). One geom per library hull, in a collision class nothing collides with, keeps it; they sit
    # just under the floor (not far away: the model extent sets the cameras' near clipping plane).
    for o, obj in enumerate(objects if hull_holders else []):
        for k in range(n_pieces(obj, root)):
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"lib{o}_hull{k}", group=5,
                                    contype=HULL_HOLDER, conaffinity=0, rgba=[0, 0, 0, 0],
                                    pos=[cfg.table.edge_x - cfg.table.size[0] / 2, 0, cfg.floor_z - 0.3])
    if field or getattr(cfg.table, "legs", False):
        add_table_legs(spec, cfg)
    return contact_preset(spec.compile(), cfg, robot.pads)


def slot_hulls(objects: list[LibObject], root: Path) -> int:
    """Collision geoms per slot body: `MAX_HULLS` for YCB, the most pieces of any object for GSO."""
    return max(n_pieces(o, root) for o in objects) if any(o.body for o in objects) else MAX_HULLS


def contact_preset(m: mujoco.MjModel, cfg, pads: tuple[str, ...]) -> mujoco.MjModel:
    """`contact: stiff`: shorter contact time constants (dampratio 1) for every colliding geom: `pads`
    (`contact_stiff.pad`) and everything else, hand links, object hulls, table (`contact_stiff.rigid`). MuJoCo's
    contact stiffness scales with 1 / timeconst^2 and with the colliding bodies' mass, so the default 0.02 s (0.06 s on
    the Sharpa pads) let light objects and the pads overlap by up to centimetres under the arm's force. `soft`: the
    MJCF values. Returns `m`."""
    if getattr(cfg, "contact", "soft") != "stiff":
        return m
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            pad = m.geom(g).name in pads
            m.geom_solref[g] = (cfg.contact_stiff.pad if pad else cfg.contact_stiff.rigid, 1.0)
    return m
