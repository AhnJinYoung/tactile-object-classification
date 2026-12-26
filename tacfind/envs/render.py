"""CPU rendering of one world (EGL offscreen) from one or several tiled cameras, and an mp4 recorder with a small
text/bar overlay and a caption band.

Rendering never touches the simulation backend's state: the world's qpos is copied into a private MjData.
Set `MUJOCO_GL=egl` before importing mujoco on a headless machine.
"""

from pathlib import Path

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.scene import HAND

TARGET_RGBA = (0.2, 0.9, 0.3, 0.25)
PIN_RGBA = (0.1, 1.0, 0.2, 1.0)  # solid marker floating above the target (render-only scene geoms, no physics)
TURNS = (0.0, 40.0, -40.0, 80.0, -80.0, 120.0, -120.0, 160.0, -160.0)  # deg, tried in order by `face: arm` views


class WorldRenderer:
    """Renders world i of a `BinEnv` with the textured objects; a translucent green sphere and a solid green pin above
    it mark the target (find task and the collect task's target gate only), red dots the tactile contact points.

    Args:
        env: the environment.
        views: names of the views in the config node `render.<group>` tiled left to right (each `render.view_size`);
            None = the single config `render.camera` at the full buffer size. A view may `track` the tcp or the pinch
            point (midway between the thumb pad and the index / middle pads), or (`lift`) rise with a lifted hand,
            and, with `face: arm`, take its azimuth relative to looking at the hand towards the forearm, turned per
            frame by the first of `TURNS` whose lines of sight are clear (rays from the camera to the tracked point,
            the five pads and, tracking the tcp, the palm meet no arm link); the turn in use is kept while it stays
            clear, so the camera does not flicker.
        group: the render node holding the views ("views": training videos; "showcase_views"; "find_views").
    """

    def __init__(self, env: BinEnv, views: list[str] | None = None, group: str = "views"):
        rc = env.cfg.render
        self.env, self.model = env, env.textured_model()
        self.data = mujoco.MjData(self.model)
        node = getattr(rc, group)
        self.views = [(name, getattr(node, name)) for name in views] if views else [("", rc.camera)]
        m = self.model
        self.pads = [m.geom(name).id for name in env.robot.pads]
        self.elbow = m.body(env.robot.elbow).id
        self.palm = m.body(env.robot.hand_root).id
        names = [m.body(int(b)).name for b in m.geom_bodyid]
        self.arm_geom = np.array([b > 0 and not n.startswith(("obj", HAND, "table")) for b, n in
                                  zip(m.geom_bodyid, names)])  # the robot without the hand
        self.turn, self.world = {}, None  # view name -> azimuth turn in use (deg), for the world rendered last
        w, h = rc.view_size if views else (rc.width, rc.height)
        self.renderer = mujoco.Renderer(self.model, h, w)
        self.cam = mujoco.MjvCamera()

    def __call__(self, i: int, st: dict | None = None) -> np.ndarray:
        """RGB frame (H, W x n_views, 3) uint8 of world i, each view labelled in its top-right corner: its current
        state, or a stored display state `st` (numpy "qpos", "tcp", "pts", "pts_valid" as in `BinEnv.world_state`;
        "table_dz" its table height, m, "taxels" (P,) N of a hand with pressure points)."""
        m, d = self.model, self.data
        st = self.env.world_state(i) if st is None else st
        self.env.paint(m, i, st.get("table_dz"))
        d.qpos[:] = st["qpos"]
        mujoco.mj_forward(m, d)
        tiles = []
        pads = d.geom_xpos[self.pads]  # (5, 3) thumb .. pinky
        anchor = {"tcp": st["tcp"], "pinch": (pads[0] + pads[1:3].mean(0)) / 2}
        to_arm = d.xpos[self.elbow, :2] - anchor["tcp"][:2]  # camera on the far side: the forearm behind the hand
        facing = np.degrees(np.arctan2(to_arm[1], to_arm[0]))
        if i != self.world:
            self.turn, self.world = {}, i
        for name, v in self.views:
            self.cam.lookat[:] = np.asarray(v.lookat) + anchor.get(getattr(v, "track", None), 0.0)
            if getattr(v, "track", None) == "lift":  # rise with a lifted hand by half its height above the lookat
                self.cam.lookat[2] += max(0.0, st["tcp"][2] - v.lookat[2]) / 2
            self.cam.distance, self.cam.elevation, self.cam.azimuth = v.distance, v.elevation, v.azimuth
            if getattr(v, "face", None) == "arm":
                az = v.azimuth + facing
                turns = ([self.turn[name]] if name in self.turn else []) + list(TURNS)
                look = self.cam.lookat.copy()
                points = [look, *pads] + [d.xpos[self.palm]] * (getattr(v, "track", None) == "tcp")
                self.turn[name] = next((t for t in turns if self._clear(look, points, az + t, v)), 0.0)
                self.cam.azimuth = az + self.turn[name]
            self.renderer.update_scene(d, self.cam)
            self._marks(d, st)
            img = Image.fromarray(self.renderer.render())
            ImageDraw.Draw(img).text((img.width - 8 - 6 * len(name), 6), name, fill=(255, 255, 255))
            tiles.append(np.asarray(img))
        return np.concatenate(tiles, 1)

    def _clear(self, lookat: np.ndarray, points: list, azimuth: float, v) -> bool:
        """No arm link between a camera of view `v` at `azimuth` (deg) around `lookat` and any of `points`."""
        a, e = np.radians(azimuth), np.radians(v.elevation)
        eye = lookat - v.distance * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # MuJoCo
        geom = np.zeros(1, np.int32)
        for p in points:
            ray = p - eye
            hit = mujoco.mj_ray(self.model, self.data, eye, ray / np.linalg.norm(ray), None, 1, -1, geom)
            if 0 <= hit < np.linalg.norm(ray) and self.arm_geom[geom[0]]:
                return False
        return True

    def _marks(self, d: mujoco.MjData, st: dict) -> None:
        """Target sphere and pin (find task, target gate) and contact dots, added to the scene of the current view."""
        scn, eye = self.renderer.scene, np.eye(3).ravel()
        if "taxels" in st:  # pressure points: dark at rest, then yellow (0.1 N) to red (3 N and more)
            t, heat = self.env.pressure.taxels, np.clip(np.log10(np.maximum(st["taxels"], 1e-9) / 0.1) / 1.5, 0, 1)
            body = t.body[t.link].cpu().numpy()
            at = d.xpos[body] + np.einsum("pij,pj->pi", d.xmat[body].reshape(-1, 3, 3), t.pos.cpu().numpy())
            marks = [(p, 0.0022, (1, 0.9 * (1 - h), 0, 1)) if f > 0 else (p, 0.0012, (0.25, 0.3, 0.4, 1))
                     for p, h, f in zip(at, heat, st["taxels"])]
        else:
            marks = [(p, 0.006, (1, 0.1, 0.1, 1)) for p in st["pts"][st["pts_valid"]]]
        gated = self.env.task is None or getattr(self.env.task, "gate", None) is not None
        if gated and bool(st.get("target_present", True)):  # a target that is not on the table has no marker
            target = int(st["active_body"][st["target_slot"]])
            radius = float(self.env.clouds[int(st["target_lib"]), :, :3].norm(dim=-1).max()) + 0.01
            marks += [(d.xpos[target], radius, TARGET_RGBA), (d.xpos[target] + [0, 0, radius + 0.03], 0.012, PIN_RGBA)]
        for pos, size, rgba in marks:
            if scn.ngeom < scn.maxgeom:
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [size, 0, 0], pos, eye, rgba)
                scn.ngeom += 1

    def close(self) -> None:
        """Free the GL context."""
        self.renderer.close()


def overlay(frame: np.ndarray, values: dict[str, float], text: str = "") -> np.ndarray:
    """Draw named scalars in [0, 1] as horizontal bars (plus a text line) in the top-left corner of a frame."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    for k, (name, v) in enumerate(values.items()):
        y = 8 + 16 * k
        draw.rectangle([8, y, 108, y + 10], outline=(255, 255, 255))
        draw.rectangle([8, y, 8 + int(100 * float(np.clip(v, 0, 1))), y + 10], fill=(80, 200, 120))
        draw.text((114, y - 1), f"{name} {float(v):.2f}", fill=(255, 255, 255))
    if text:
        draw.text((8, 8 + 16 * len(values)), text, fill=(255, 255, 255))
    return np.asarray(img)


def caption(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """Append a black band with one text line per entry under a frame (H, W, 3) -> (H + 14 x lines + 6, W, 3)."""
    img = Image.new("RGB", (frame.shape[1], frame.shape[0] + 14 * len(lines) + 6))
    img.paste(Image.fromarray(frame))
    draw = ImageDraw.Draw(img)
    for k, line in enumerate(lines):
        draw.text((8, frame.shape[0] + 3 + 14 * k), line, fill=(255, 255, 255))
    return np.asarray(img)


class VideoRecorder:
    """Collects frames and writes an mp4.

    Args:
        path: output file (.mp4); parent directories are created.
        fps: frames per second (the env control rate gives real time).
    """

    def __init__(self, path: Path, fps: float):
        self.path, self.fps, self.frames = Path(path), fps, []

    def add(self, frame: np.ndarray) -> None:
        """Append one RGB frame."""
        self.frames.append(frame)

    def save(self) -> Path:
        """Write the video and return its path."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(self.path, self.frames, fps=self.fps, macro_block_size=1)
        return self.path
