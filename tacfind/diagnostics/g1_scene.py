"""Pictures and checks of the G1 + Revo 2 Touch setting, before anything is trained on it.

    MUJOCO_GL=egl python -m tacfind.diagnostics.g1_scene pictures|reach|torque|warp --out DIR
pictures: setting.png, heights.png, hand.png. reach: reach.npz and tables of the reachable zone (`g1_reach.py`).
torque: gravity load against the motor limits (after reach). warp: MuJoCo Warp compile check and contacts.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from tacfind.envs.scene import HAND, add_object  # noqa: E402
from tacfind.envs.ycb import MESH_DIR  # noqa: E402
from tacfind.robots import revo2, revo2_touch  # noqa: E402
from tacfind.robots.arm_ik import arm_pose  # noqa: E402
from tacfind.robots.g1_revo2 import ARM, HOME, Scene, build_spec, library_object, start  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "third_party"
HEIGHTS = (0.50, 0.57, 0.65)  # lowest (1.5 cm above the thighs), middle, highest table, m
# name: x, y (world, m), turn about z (deg); z above the table comes from the object's own size
LAYOUT = {"rubiks_cube": (0.33, 0.03, 20), "tomato_soup_can": (0.47, -0.02, 0), "banana": (0.36, -0.36, 60),
          "mug": (0.50, -0.30, 200), "tennis_ball": (0.30, 0.17, 0), "mustard_bottle": (0.62, 0.12, 30),
          "potted_meat_can": (0.62, -0.16, 80)}
ZONE, ZONE_SIZE = (0.35, -0.10), (0.20, 0.50)  # recommended object zone with a fixed waist: centre, size (x, y), m
HOVER = (0.38, -0.16)  # grasp centre of the picture pose, m
FINGER_RGB, PALM_RGB, INK = (240, 120, 20), (20, 120, 220), (30, 32, 38)
FONT = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")


def studio(spec: mujoco.MjSpec, size: tuple[int, int]) -> mujoco.MjModel:
    """Compile with a neutral background, soft lights and an offscreen buffer of twice `size` (w, h)."""
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 2 * size[0], 2 * size[1]
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.40] * 3, [0.18] * 3
    spec.visual.headlight.specular, spec.visual.quality.shadowsize = [0.05] * 3, 8192
    spec.add_material(name="matt", rgba=[0.80, 0.81, 0.83, 1], specular=0.0, shininess=0.0)
    for geom in spec.geoms:
        if geom.name == "floor":
            geom.material = "matt"
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, width=64, height=384, rgb1=[0.93, 0.94, 0.95],
                     rgb2=[0.93, 0.94, 0.95], builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT)
    for pos, power, shadow in (((1.2, -1.2, 2.6), 0.42, True), ((0.8, 1.8, 2.2), 0.22, False)):
        aim = np.array([0.2, 0.0, 0.5]) - pos
        spec.worldbody.add_light(pos=pos, dir=aim / np.linalg.norm(aim), diffuse=[power] * 3, specular=[0.1] * 3,
                                 castshadow=shadow, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    return spec.compile()


def panel(m: mujoco.MjModel, d: mujoco.MjData, view: tuple, size: tuple[int, int], label: str,
          dots: list | None = None) -> np.ndarray:
    """One labelled image (h, w, 3). view: azimuth, elevation (deg), distance (m), look-at point; dots: (position,
    radius m, rgb) spheres. Rendered at twice the size and scaled down."""
    renderer, cam, opt = mujoco.Renderer(m, 2 * size[1], 2 * size[0]), mujoco.MjvCamera(), mujoco.MjvOption()
    cam.azimuth, cam.elevation, cam.distance, cam.lookat[:] = view
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    renderer.update_scene(d, cam, opt)
    for pos, radius, rgb in dots or []:
        scn = renderer.scene
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [radius, 0, 0], pos, np.eye(3).ravel(),
                            [*np.divide(rgb, 255), 1])
        scn.geoms[scn.ngeom].emission = 0.5
        scn.ngeom += 1
    img = Image.fromarray(renderer.render()).resize(size, Image.LANCZOS)
    renderer.close()
    return write(img, label)


def write(img: Image.Image, label: str, size: int = 44, at: tuple = (28, 22), fill: tuple = INK) -> np.ndarray:
    """Draw `label` on an image; returns the array."""
    ImageDraw.Draw(img).multiline_text(at, label, font=ImageFont.truetype(FONT, size), fill=fill, spacing=10)
    return np.asarray(img)


def ycb_low(name: str) -> float:
    """Lowest z of a YCB object's collision hulls in its own frame, m."""
    return min(revo2.load_stl(p)[..., 2].min() for p in (ROOT / MESH_DIR / name).glob("textured_coacd_*.stl"))


def tabletop(table_z: float, size: tuple[int, int]) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """The scene with the `LAYOUT` objects come to rest (1.5 s of physics, the arm at its start pose), then the right
    hand over the table."""
    poses = np.array([(x, y, -ycb_low(n) + 0.002, np.cos(np.radians(a) / 2), 0, 0, np.sin(np.radians(a) / 2))
                      for n, (x, y, a) in LAYOUT.items()])
    m = studio(build_spec(ROOT, Scene(table_z=table_z, objects=tuple(LAYOUT), poses=poses)), size)
    d = start(m)
    for _ in range(750):
        mujoco.mj_step(m, d)
    pose = arm_pose(m, (*HOVER, table_z + 0.12), heading=(0.98, 0.2))
    qpos, d = d.qpos.copy(), start(m, pose)
    free = m.nq - 7 * len(LAYOUT)
    d.qpos[free:] = qpos[free:]
    mujoco.mj_forward(m, d)
    deep = [(m.geom(a).name, m.geom(b).name, x) for (a, b), x in zip(d.contact.geom, d.contact.dist) if x < -0.001]
    print(f"table {table_z:.2f} m: hand pose {np.round(pose, 3).tolist()}, overlaps over 1 mm: {deep}")
    return m, d


def hand_scene(size: tuple[int, int], obj: str | None = None) -> tuple[mujoco.MjModel, mujoco.MjData, dict]:
    """The right hand alone, fingers up (its base frame = world); with `obj`, that YCB object floats in the open hand
    and the motors close on it for 2 s of physics (gravity off). Returns model, data and the touch points."""
    spec = mujoco.MjSpec()
    spec.option.timestep, spec.option.gravity, spec.option.impratio = 0.002, [0, 0, 0], 10
    spec.option.integrator, spec.option.cone = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.attach(revo2.hand_spec(ROOT, "right"), frame=spec.worldbody.add_frame(), prefix=HAND)
    revo2.add_finger_pairs(spec)
    if obj:
        add_object(spec, 0, library_object(obj), ROOT, textured=True)
        spec.body("obj0").pos, spec.body("obj0").quat = [0.044, 0.02, 0.085], [np.sqrt(0.5), -np.sqrt(0.5), 0, 0]
    m = studio(spec, size)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, revo2_touch.touch_points(ROOT)


def set_motors(m: mujoco.MjModel, d: mujoco.MjData, q: tuple) -> None:
    """Put the 6 motors of a hand scene at q (rad), mimic joints consistent."""
    for motor, x in zip(revo2.MOTORS, q):
        d.joint(f"{HAND}right_{motor}_joint").qpos[0] = d.actuator(f"{HAND}right_{motor}_joint").ctrl[0] = x
    for e in range(m.neq):
        d.qpos[m.jnt_qposadr[m.eq_obj1id[e]]] = m.eq_data[e, 1] * d.qpos[m.jnt_qposadr[m.eq_obj2id[e]]]
    mujoco.mj_forward(m, d)


def close_hand(m: mujoco.MjModel, d: mujoco.MjData) -> None:
    """Close the opposed thumb and the fingers on the object: targets ramp in 1 s and lead the joints by at most
    0.06 rad (60 % of full torque); the object is slowed for 1.2 s, then left free for 2 s."""
    first, last = np.array([1.0, 0.0, 0.05, 0.05, 0.05, 0.05]), np.array([1.0, 0.6, 1.4, 1.4, 1.4, 1.4])
    set_motors(m, d, first)
    motor_q, free = m.jnt_qposadr[m.actuator_trnid[:, 0]], slice(m.nv - 6, m.nv)
    for i in range(1600):
        m.dof_damping[free] = 20.0 if i < 600 else 0.0
        d.ctrl[:] = np.minimum(first + (last - first) * i / 500, d.qpos[motor_q] + 0.06)
        mujoco.mj_step(m, d)
    links = {m.body(m.geom_bodyid[g]).name for pair in d.contact.geom for g in pair} - {"obj0"}
    print(f"grasp: touched by {sorted(x.removeprefix(HAND) for x in links)}; {d.ncon} contacts, deepest overlap "
          f"{-1000 * d.contact.dist.min():.2f} mm, object speed {1000 * np.linalg.norm(d.qvel[-6:-3]):.1f} mm/s")


def dots(d: mujoco.MjData, points: dict) -> list:
    """Touch points as spheres 1.5 mm in radius standing half out of the surface, fingers and palm in two colours."""
    out = []
    for i, link in enumerate(points["link"]):
        rot = d.body(link).xmat.reshape(3, 3)
        out.append((d.body(link).xpos + rot @ points["pos"][i], 0.0015, FINGER_RGB if i < 45 else PALM_RGB))
    return out


def flat_map(size: tuple[int, int]) -> np.ndarray:
    """The official order of the points as a flat map, right hand seen from the palm side (thumb on the right)."""
    img = Image.new("RGB", size, (255, 255, 255))
    draw, small, big = ImageDraw.Draw(img), ImageFont.truetype(FONT, 17), ImageFont.truetype(FONT, 26)

    def patch(cells: tuple, x0: float, y0: float, dx: float, dy: float, rgb: tuple) -> None:
        for n, (row, col) in enumerate(cells, 1):
            x, y = x0 + col * dx, y0 + row * dy
            draw.ellipse([x - 16, y - 16, x + 16, y + 16], fill=rgb)
            draw.text((x, y), str(n), font=small, fill=(255, 255, 255), anchor="mm")

    left, step = 0.13 * size[0], 0.18 * size[0]
    for k, finger in enumerate(("Little", "Ring", "Middle", "Index", "Thumb")):
        draw.text((left + k * step, 118), finger, font=big, fill=INK, anchor="mm")
        patch(revo2_touch.FINGER_MAP, left + k * step - 38, 160, 38, 30, FINGER_RGB)
    draw.text((left - 40, 375), "Palm", font=big, fill=INK, anchor="lm")
    patch(revo2_touch.PALM_MAP, left - 20, 420, 56, 38, PALM_RGB)
    write(img, "5 fingers x 9 points\n+ 46 palm points\n= 91 pressure points", 26, (int(0.52 * size[0]), 640))
    write(img, "Number and order: official.\nPlace on the hand: our\nassumption (not published).", 22,
          (int(0.52 * size[0]), 765), (120, 60, 20))
    return write(img, "Order of the points", 44)


def pictures(out: Path) -> None:
    """Write setting.png, heights.png and hand.png."""
    (m, d), look = tabletop(HEIGHTS[1], size := (1000, 900)), (0.22, -0.02, 0.56)
    views = [((142, -26, 2.0, (0.25, -0.05, 0.55)), "Overview"), ((90, -4, 1.9, look), "Side"),
             ((180, -10, 1.95, look), "Front"), ((0, -89.9, 1.75, (0.27, -0.02, 0.6)), "Top")]
    tiles = [panel(m, d, v, size, name) for v, name in views]
    seat = m.geom("seat").pos[2] + m.geom("seat").size[2]
    note = f"table {100 * HEIGHTS[1]:.0f} cm high, seat {100 * seat:.0f} cm high"
    tiles[0] = write(Image.fromarray(tiles[0]), note, 28, (28, 82))
    Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).save(out / "setting.png")
    rows = [[], []]
    for z, name in zip(HEIGHTS, ("Lowest", "Middle", "Highest")):
        m, d = tabletop(z, size)
        for row, (view, _) in zip(rows, views):
            row.append(panel(m, d, view, size, ""))
        rows[0][-1] = write(Image.fromarray(rows[0][-1]), f"{name}: table {100 * z:.0f} cm", 60)
    Image.fromarray(np.vstack([np.hstack(r) for r in rows])).save(out / "heights.png")
    m, d, points = hand_scene(size)  # opens at zero: all fingers straight
    tiles = [panel(m, d, (180, 0, 0.29, (0, 0.022, 0.085)), size, "Palm side", dots(d, points))]
    set_motors(m, d, (0.9, 0.1, 0.35, 0.35, 0.35, 0.35))
    tiles.append(panel(m, d, (205, -48, 0.27, (0.02, 0.015, 0.085)), size, "Finger side", dots(d, points)))
    m, d, points = hand_scene(size, "tomato_soup_can")
    close_hand(m, d)
    m.geom("obj0_visual").rgba[3] = 0.4  # see the points through the can
    view = (215, -15, 0.29, (0.02, 0.02, 0.08))
    tiles += [panel(m, d, view, size, "Holding a can (drawn see-through)", dots(d, points)), flat_map(size)]
    Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).save(out / "hand.png")


def gravity_load(out: Path) -> None:
    """Gravity torque of arm, hand and a 0.5 kg object at the grasp centre, as a share of each motor's limit: named
    poses and every collision-free pose of the reach search (out/reach.npz)."""
    m = build_spec(ROOT, Scene()).compile()
    d, jac = mujoco.MjData(m), np.zeros((3, m.nv))
    adr, dof = [m.joint(j).qposadr[0] for j in ARM], [m.joint(j).dofadr[0] for j in ARM]
    limit = m.jnt_actfrcrange[[m.joint(j).id for j in ARM], 1]
    site, body = m.site(f"{HAND}right_tcp").id, int(m.site(f"{HAND}right_tcp").bodyid[0])

    def share(q: np.ndarray) -> np.ndarray:
        d.qpos[adr] = q
        mujoco.mj_forward(m, d)
        mujoco.mj_jac(m, d, jac, None, d.site_xpos[site], body)
        return np.abs(d.qfrc_bias[dof] + 0.5 * 9.81 * jac[2, dof]) / limit

    poses = {"start": HOME, "arm straight ahead": (-np.pi / 2, 0, 0, np.pi / 2, 0, 0, 0),
             "arm out to the side": (0, -np.pi / 2, 0, np.pi / 2, 0, 0, 0)}
    print("share of the motor limit  " + "  ".join(j.removeprefix("right_").removesuffix("_joint") for j in ARM))
    for name, q in poses.items():
        print(f"{name:26s}", np.round(share(np.array(q)), 2))
    q = np.load(out / "reach.npz")["q_fixed"]
    loads = np.array([share(x) for x in q])
    print(f"worst of {len(q)} work poses  ", np.round(loads.max(0), 2), "median", np.round(np.median(loads, 0), 2))


def warp_check(worlds: int = 16, steps: int = 200) -> None:
    """Compile the full scene for MuJoCo Warp, step `worlds` copies with a hand closed around a can over the table and
    print contacts and constraint rows per world, next to CPU MuJoCo."""
    import mujoco_warp as mjw
    small, held, _ = hand_scene((100, 100), "tomato_soup_can")
    close_hand(small, held)
    names = tuple(n for n in LAYOUT if n != "tomato_soup_can") + ("tomato_soup_can",)  # the held can comes last
    poses = np.array([(*LAYOUT[n][:2], -ycb_low(n) + 0.002, 1, 0, 0, 0) for n in names])
    m = build_spec(ROOT, Scene(objects=names, poses=poses)).compile()
    d = start(m)
    for j in range(small.njnt - 1):  # hand joints, then the can relative to the hand base
        d.joint(small.joint(j).name).qpos[:] = held.qpos[small.jnt_qposadr[j]]
    d.ctrl[-6:] = held.ctrl
    base, quat = d.body(f"{HAND}right_hand_base_link"), np.zeros(4)
    d.qpos[-7:-4] = base.xpos + base.xmat.reshape(3, 3) @ held.qpos[-7:-4]
    mujoco.mju_mulQuat(quat, base.xquat, held.qpos[-4:])
    d.qpos[-4:] = quat
    mujoco.mj_forward(m, d)
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nworld=worlds, nconmax=192, njmax=1024)
    contacts, rows, first = [], [], d.qpos[-7:-4].copy()
    for _ in range(steps):
        mjw.step(mw, dw)
        mujoco.mj_step(m, d)
        contacts.append(dw.nacon.numpy()[0] / worlds)
        rows.append(dw.nefc.numpy().max())
    q, slip = dw.qpos.numpy(), np.linalg.norm(d.qpos[-7:-4] - first)
    apart, flags = np.abs(q[:, -7:-4] - d.qpos[-7:-4]).max(), int(dw.overflow.numpy().max())
    print(f"Warp, {worlds} worlds, {steps} steps: contacts per world mean {np.mean(contacts):.0f} max "
          f"{max(contacts):.0f}, constraint rows max {max(rows)}, overflow flags {flags}, finite {bool(np.isfinite(q).all())}; CPU "
          f"{d.ncon} contacts, {d.nefc} rows; held can: {1000 * apart:.1f} mm from CPU, slipped {1000 * slip:.1f} mm")


def reach(out: Path, device: str) -> None:
    """Search with a fixed and with a free waist; prints the table and writes reach.npz."""
    from tacfind.diagnostics import g1_reach as r
    heights, data = np.array([0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 1.2]), {}
    for waist, name in ((False, "fixed"), (True, "free")):
        res = r.reach_maps(ROOT, waist, heights, device)
        data |= {f"{k}_{name}": v for k, v in res.items()}
        print(f"\nwaist {name}: share of a 0.45 x 0.60 m zone at its best place | largest fully reached zone")
        for h, z in enumerate(heights):
            for e, edge in enumerate(r.EDGES):
                if data["fits_fixed"][h, e]:  # the resting left arm counts for both
                    full = r.largest_zone(res["reach"][h, e], edge)
                    today = r.best_window(res["reach"][h, e], edge, (0.45, 0.6))[0]
                    print(f"table {z:.2f} edge {edge:.2f}: {today:4.0%}"
                          f" | {full[1][0]:.2f} x {full[1][1]:.2f} m at ({full[2][0]:.2f}, {full[2][1]:.2f})")
        e = r.EDGES.index(Scene.edge_x)
        for centre, size in ((ZONE, ZONE_SIZE), r.common_zone(res["reach"][:, e], heights, HEIGHTS, Scene.edge_x)):
            print(f"\nzone {size[0]:.2f} x {size[1]:.2f} m at {np.round(centre, 3)}, edge {Scene.edge_x}: reached | "
                  "palm flat | palm tilted | both")
            for h in np.flatnonzero((heights >= HEIGHTS[0]) & (heights <= HEIGHTS[-1])):
                maps = [res[k][h, e] for k in ("reach", "flat", "tilted")]
                print(f"table {heights[h]:.2f}: " + " | ".join(f"{r.zone_share(x, centre, size):4.0%}"
                                                              for x in (*maps, maps[1] & maps[2])))
    np.savez(out / "reach.npz", heights=heights, edges=r.EDGES, xs=r.XS, ys=r.YS, **data)


def main() -> None:
    """Command line: see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("pictures", "reach", "torque", "warp"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda", help="torch device of the reach search")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dict(pictures=lambda: pictures(args.out), reach=lambda: reach(args.out, args.device),
         torque=lambda: gravity_load(args.out), warp=warp_check)[args.what]()


if __name__ == "__main__":
    main()
