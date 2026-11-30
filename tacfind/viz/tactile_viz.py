"""Tactile diagnostic, figures: what the simulated fingertip sensing of the Sharpa Wave hand really is.

Not part of the training pipeline. Simulation side and numbers: `tactile_probe.py`; settings:
`configs/diagnostics/tactile_viz.yaml`.
    MUJOCO_GL=osmesa python -m tacfind.viz.tactile_viz [--only mug,bump]
Writes to `out`: sensor_layout.png; per scenario <name>.mp4 (three camera views over a tactile panel) and
<name>_hold.png (firm hold, or the deepest push for the bump); summary.json. The simulation has no taxel grid: the
per-pad maps show raw simulator contact points (diagnostic only) next to the single reading the policy receives.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from tacfind.envs.bin_env import REPO, plain  # noqa: E402
from tacfind.envs.render import VideoRecorder  # noqa: E402
from tacfind.envs.scene import FINGERS, HAND, build_scene  # noqa: E402
from tacfind.proc import set_title  # noqa: E402
from tacfind.viz.tactile_probe import Recorder, bump_scenario, lift_scenario, pad_frames, summarize  # noqa: E402

CONFIG = REPO / "configs" / "diagnostics" / "tactile_viz.yaml"
COLORS = ("#e6550d", "#3182bd", "#31a354", "#756bb1", "#d6a000")  # thumb..pinky
SIGNALS = "per pad: contact flag, 6-D wrench (force N, moment N m), force-weighted contact point, object surface normal"


class Views:
    """Textured render of a recorded scenario from the config's training-video views (overview, side, hand close-up),
    with each valid pad's force drawn as an arrow in its colour (`arrow_scale` m per N, ending at the contact point)."""

    def __init__(self, cfg, model: mujoco.MjModel, arrow_scale: float):
        self.cfg, self.m, self.scale = cfg, model, arrow_scale
        self.d, (w, h) = mujoco.MjData(model), cfg.render.view_size
        self.r, self.cam = mujoco.Renderer(model, h, w), mujoco.MjvCamera()

    def __call__(self, s: dict) -> np.ndarray:
        """(H, 3 W, 3) uint8 frame of step record `s`."""
        self.d.qpos[:] = s["qpos"]
        mujoco.mj_forward(self.m, self.d)
        tiles = []
        for name in ("overview", "side", "hand"):
            v = getattr(self.cfg.render.views, name)
            self.cam.lookat[:] = np.asarray(v.lookat) + (s["tcp"] if getattr(v, "track", None) == "tcp" else 0.0)
            self.cam.distance, self.cam.azimuth, self.cam.elevation = v.distance, v.azimuth, v.elevation
            self.r.update_scene(self.d, self.cam)
            scn = self.r.scene
            for k in np.flatnonzero(s["valid"]):
                if scn.ngeom < scn.maxgeom:
                    rgba = np.array([*matplotlib.colors.to_rgb(COLORS[k]), 1.0], np.float32)
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                        rgba)
                    p = s["point_base"][k]
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.004, p - self.scale * s["f_base"][k], p)
                    scn.ngeom += 1
            tiles.append(self.r.render())
        return np.concatenate(tiles, 1)

    def close(self) -> None:
        self.r.close()


def pad_map(ax, pad: dict, s: dict, k: int, fmax: float) -> None:
    """One pad in its own plane (u along the pad, v across, mm): raw contacts kept by the pad filter (circles on the
    elastomer, squares on the phalanx hull; size and colour = normal force) and the policy's reading (cross = contact
    point, red = in-plane share of the force, blue = in-plane part of the surface normal)."""
    ax.cla()
    ax.scatter(*pad["outline"].T, s=1, c="#dddddd")
    raw = s["raw"][k]
    for mask, marker in ((raw["elastomer"], "o"), (~raw["elastomer"], "s")):
        if mask.any():
            ax.scatter(*raw["uvn"][mask, :2].T, s=15 + 120 * raw["fn"][mask] / fmax, c=raw["fn"][mask], cmap="viridis",
                       vmin=0, vmax=fmax, marker=marker, edgecolors="k", linewidths=0.3)
    if s["valid"][k]:
        p, f, n = s["point"][k], s["f_pad"][k], s["n_pad"][k]
        ax.plot(*p[:2], "x", c="crimson", ms=11, mew=2.5)
        ax.arrow(*p[:2], *(10.0 * f[:2] / max(np.linalg.norm(f), 1e-9)), color="red", width=0.25,
                 length_includes_head=True)  # in-plane share of the pad force: 10 mm = all of |F|
        ax.arrow(*p[:2], *(6.0 * n[:2]), color="blue", width=0.25, length_includes_head=True)
    half = np.abs(pad["outline"]).max(0) + 3
    ax.set(xlim=(-half[0], half[0]), ylim=(-half[1], half[1]), aspect="equal")
    ax.tick_params(labelsize=6)
    state = f"|F| {s['force'][k]:.2f} N" if s["valid"][k] else "no reading"
    ax.set_title(f"{FINGERS[k]}: {len(raw['fn'])} raw, {state}", fontsize=8, color=COLORS[k])


def tactile_frame(fig, axes: dict, rec: Recorder, t: int, image: np.ndarray, title: str,
                  threshold: float) -> np.ndarray:
    """Draw step t of a recording into the panel figure and return it as an RGB array."""
    steps, s, dt = rec.steps, rec.steps[t], 1.0 / 20
    force = np.array([x["force"] for x in steps])  # (T, 5)
    fmax = max([1.0] + [float(x["fn"].max()) for st in steps for x in st["raw"] if len(x["fn"])])
    axes["img"].cla()
    axes["img"].imshow(image)
    axes["img"].axis("off")
    axes["img"].set_title(f"{title}   t = {t * dt:.2f} s   phase: {s['phase']}   object lowest point "
                          f"{1000 * s['height']:.0f} mm above the table\nhand-object contacts in the simulator: "
                          f"{s['hand_obj']}, kept by the pad filter: {s['kept']}", fontsize=10)
    for k in range(len(FINGERS)):
        pad_map(axes["pads"][k], rec.pads[k], s, k, fmax)
    ax = axes["bar"]
    ax.cla()
    ax.bar(range(5), s["force"], color=COLORS)
    ax.axhline(threshold, ls="--", c="k", lw=0.8)
    ax.set(xticks=range(5), ylim=(0, 1.1 * max(force.max(), 1.0)), ylabel="|F| per pad, N")
    ax.set_xticklabels([f[:2] for f in FINGERS], fontsize=7)
    ax = axes["trace"]
    ax.cla()
    time = np.arange(len(steps)) * dt
    for j, name in enumerate(dict.fromkeys(x["phase"] for x in steps)):
        idx = [i for i, x in enumerate(steps) if x["phase"] == name]
        ax.axvspan(time[idx[0]], time[idx[-1]] + dt, alpha=0.08, color="kb"[j % 2])
        ax.text(time[idx[0]], 1.04, name, transform=ax.get_xaxis_transform(), fontsize=7)
    touch = np.flatnonzero(force.max(1) >= threshold)
    if len(touch):
        ax.axvline(time[touch[0]], c="k", lw=0.8)
        ax.text(time[touch[0]], 0.9, " touch", transform=ax.get_xaxis_transform(), fontsize=7)
    for k in range(5):
        ax.plot(time[:t + 1], force[:t + 1, k], c=COLORS[k], lw=1.2, label=FINGERS[k])
    ax.axvline(time[t], c="r", lw=0.6)
    ax.set(xlim=(0, time[-1] + dt), ylim=(0, 1.1 * max(force.max(), 1.0)), xlabel="time, s", ylabel="|F|, N")
    ax.legend(fontsize=6, ncol=5, loc="upper left")
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def panel_figure() -> tuple:
    """The fixed panel layout: three views on top, five pad maps, then the |F| bars and the force traces."""
    fig = plt.figure(figsize=(14.4, 10.4), dpi=100)
    axes = {"img": fig.add_axes([0.0, 0.61, 1.0, 0.33]),
            "pads": [fig.add_axes([0.03 + 0.195 * k, 0.32, 0.17, 0.2]) for k in range(5)],
            "bar": fig.add_axes([0.05, 0.06, 0.15, 0.18]), "trace": fig.add_axes([0.27, 0.06, 0.70, 0.18])}
    fig.text(0.01, 0.585, "RAW SIMULATOR CONTACTS kept by the pad filter (diagnostic only, the policy never sees "
             "them): o on the elastomer, square on the phalanx hull inside the pad box; size/colour = normal force. "
             "Pad plane, mm.", fontsize=8)
    fig.text(0.01, 0.565, "WHAT THE POLICY RECEIVES per pad: x = force-weighted contact point, red = in-plane (shear) "
             "share of the pad force (10 mm = all of |F|), blue = in-plane part of the object surface normal "
             "(6 mm per unit); plus flag and 6-D wrench.", fontsize=8, color="crimson")
    fig.text(0.01, 0.545, "No taxel grid or deformation image is simulated: these few contact points are all the "
             "simulator has.", fontsize=8, color="crimson")
    return fig, axes


def project(points: np.ndarray, cam: mujoco.MjvCamera, fovy: float, w: int, h: int) -> np.ndarray:
    """Pixel coordinates (P, 2) of base-frame points (P, 3) in a free camera's image."""
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = points - (np.asarray(cam.lookat) - cam.distance * fwd)
    f = h / 2 / np.tan(np.radians(fovy) / 2)
    return np.stack([w / 2 + f * (rel @ right) / (rel @ fwd), h / 2 - f * (rel @ up) / (rel @ fwd)], 1)


def layout_figure(cfg, obj, distance: float, out: Path) -> None:
    """Sensor layout: the open hand at home from the palm side and from the side, the 5 sensing pads in colour and
    labelled with their size (mm, from the model), every other hand part grey ("no sensing in simulation")."""
    m = build_scene(cfg, REPO / cfg.assets, [obj], textured=True)
    d, pads = mujoco.MjData(m), pad_frames(m)
    hand_q = m.jnt_qposadr[m.actuator_trnid[6:, 0]]
    arm_q = [m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in range(6)]
    d.qpos[arm_q], d.qpos[hand_q] = cfg.arm_home, cfg.explorer.open
    d.qpos[m.jnt_qposadr[m.joint("obj0").id] + 2] = -0.7  # the object out of view, on the floor
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name.startswith(HAND):
            m.geom_matid[g], m.geom_rgba[g] = -1, (0.55, 0.55, 0.55, 1)
    for k, f in enumerate(FINGERS):
        g = m.geom(f"{HAND}right_{f}_elastomer_visual").id
        m.geom_rgba[g] = (*matplotlib.colors.to_rgb(COLORS[k]), 1)
    mujoco.mj_forward(m, d)
    tcp = m.site(f"{HAND}tcp").id
    rot = d.site_xmat[tcp].reshape(3, 3)
    normal = rot[:, 0] * [1, 1, 0] / np.linalg.norm(rot[:2, 0])
    centre = np.mean([d.geom_xpos[m.geom(f"{HAND}right_{f}_elastomer").id] for f in FINGERS], 0) + [0, 0, 0.05]
    lateral = np.cross([0, 0, 1.0], normal)
    w, h = cfg.render.width, cfg.render.height  # the offscreen buffer
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.6), dpi=100, gridspec_kw={"wspace": 0.75})
    cam = mujoco.MjvCamera()
    with mujoco.Renderer(m, h, w) as r:
        for ax, (title, look) in zip(axs, (("palm side", -normal), ("side view", lateral))):
            cam.lookat[:], cam.distance = centre, distance
            cam.azimuth, cam.elevation = np.degrees(np.arctan2(look[1], look[0])), -15.0
            r.update_scene(d, cam)
            ax.imshow(r.render())
            pix = project(np.array([d.geom_xpos[m.geom(f"{HAND}right_{f}_elastomer").id] for f in FINGERS]), cam,
                          m.vis.global_.fovy, w, h)
            for k, (f, p) in enumerate(zip(FINGERS, pix)):  # labels in a column right of the image
                size = pads[k]["size_mm"]
                label = f"{f} pad {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm"
                ax.annotate(label, p, xytext=(w + 20, 60 + 70 * k),
                            color=COLORS[k], fontsize=9, fontweight="bold", annotation_clip=False, va="center",
                            arrowprops={"arrowstyle": "->", "color": COLORS[k], "lw": 0.8})
            palm = project(np.array([d.site_xpos[tcp] + [0, 0, 0.06]]), cam, m.vis.global_.fovy, w, h)[0]
            ax.annotate("grey (palm, finger segments,\nback of the hand, nails):\nno sensing in simulation", palm,
                        xytext=(w + 20, 60 + 70 * 5 + 20), fontsize=9, annotation_clip=False, va="center",
                        arrowprops={"arrowstyle": "->", "lw": 0.8})
            ax.set_title(title)
            ax.axis("off")
    fig.text(0.02, -0.06, "Simulated touch: 5 fingertip pads only (thumb..pinky). " + SIGNALS + ", at 20 Hz "
             "(65 numbers per step).\nNo taxel grid or deformation image is simulated (the real sensor has a 240 x 240 "
             "deformation map); contacts on any grey part are ignored. Size = pad mesh extents along / across / normal "
             "to the pad.",
             fontsize=10)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def render_scenario(cfg, rec: Recorder, name: str, title: str, vc, out: Path) -> None:
    """The scenario video and the still at the firm hold (largest total pad force in the hold / push window)."""
    views, (fig, axes) = Views(cfg, build_scene(cfg, REPO / cfg.assets, [rec.trial.obj], textured=True),
                               vc.arrow_scale), panel_figure()
    video = VideoRecorder(out / f"{name}.mp4", vc.fps)
    win = [i for i, s in enumerate(rec.steps) if s["phase"] in ("hold", "push")]
    firm = max(win, key=lambda i: (rec.steps[i]["force"].sum(), rec.steps[i]["hand_obj"]))
    for t in range(len(rec.steps)):
        frame = tactile_frame(fig, axes, rec, t, views(rec.steps[t]), title, cfg.force_threshold)
        video.add(frame)
        if t == firm:
            plt.imsave(out / f"{name}_hold.png", frame)
    video.save()
    views.close()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="", help="comma-separated scenarios (lift object names and/or bump)")
    args = parser.parse_args()
    set_title("tactile_viz")
    vc, cfg = OmegaConf.load(CONFIG), plain(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml"))
    cfg.randomize.enabled = False
    lv, lift = OmegaConf.load(REPO / "configs" / "diagnostics" / "lift_variants.yaml"), json.loads(
        (REPO / vc.lift_file).read_text())
    out = REPO / vc.out
    out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    summary_file = out / "summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.is_file() else {}
    for name in [*vc.lift_objects, "bump"]:
        if only and name not in only:
            continue
        rec, info = bump_scenario(cfg, vc.bump) if name == "bump" else lift_scenario(cfg, lv, lift, name)
        if name == vc.lift_objects[0] or (only and name == sorted(only)[0]):
            layout_figure(cfg, rec.trial.obj, vc.layout_distance, out / "sensor_layout.png")
        title = (f"bump: back of the open hand into a resting {vc.bump.object}" if name == "bump" else
                 f"{name}: scripted lift ({info['variant']}, trial {info['trial']}, success {info['success']})")
        summary[name] = info | summarize(rec, vc.stable)
        render_scenario(cfg, rec, name, title, vc, out)
        summary_file.write_text(json.dumps(summary, indent=1))
        print(f"{name}: {json.dumps(summary[name]['pads'])}", flush=True)


if __name__ == "__main__":
    main()
