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
from tacfind.envs.scene import FINGERS, HAND

TARGET_RGBA = (0.2, 0.9, 0.3, 0.25)


class WorldRenderer:
    """Renders world i of a `BinEnv` with the textured objects; a translucent green sphere marks the target (find task
    only), red dots the tactile contact points.

    Args:
        env: the environment.
        views: names of the views in the config node `render.<group>` tiled left to right (each `render.view_size`);
            None = the single config `render.camera` at the full buffer size. A view may `track` the tcp or the pinch
            point (midway between the thumb pad and the index / middle pads) and, with `face: arm`, take its azimuth
            relative to looking at the hand towards the forearm, so the arm stays behind the hand.
        group: the render node holding the views ("views": training videos; "showcase_views").
    """

    def __init__(self, env: BinEnv, views: list[str] | None = None, group: str = "views"):
        rc = env.cfg.render
        self.env, self.model = env, env.textured_model()
        self.data = mujoco.MjData(self.model)
        node = getattr(rc, group)
        self.views = [(name, getattr(node, name)) for name in views] if views else [("", rc.camera)]
        m = self.model
        self.pads = [m.geom(f"{HAND}right_{f}_elastomer").id for f in FINGERS]
        self.elbow = next(b for b in range(m.nbody) if m.body(b).name.endswith("forearm_link"))
        w, h = rc.view_size if views else (rc.width, rc.height)
        self.renderer = mujoco.Renderer(self.model, h, w)
        self.cam = mujoco.MjvCamera()

    def __call__(self, i: int, st: dict | None = None) -> np.ndarray:
        """RGB frame (H, W x n_views, 3) uint8 of world i, each view labelled in its top-right corner: its current
        state, or a stored display state `st` (numpy "qpos", "tcp", "pts", "pts_valid" as in `BinEnv.world_state`)."""
        m, d = self.model, self.data
        st = self.env.world_state(i) if st is None else st
        self.env.paint(m, i)
        d.qpos[:] = st["qpos"]
        mujoco.mj_forward(m, d)
        tiles = []
        pads = d.geom_xpos[self.pads]  # (5, 3) thumb .. pinky
        anchor = {"tcp": st["tcp"], "pinch": (pads[0] + pads[1:3].mean(0)) / 2}
        to_arm = d.xpos[self.elbow, :2] - anchor["tcp"][:2]  # camera on the far side: the forearm behind the hand
        facing = np.degrees(np.arctan2(to_arm[1], to_arm[0]))
        for name, v in self.views:
            self.cam.lookat[:] = np.asarray(v.lookat) + anchor.get(getattr(v, "track", None), 0.0)
            self.cam.distance, self.cam.elevation = v.distance, v.elevation
            self.cam.azimuth = v.azimuth + (facing if getattr(v, "face", None) == "arm" else 0.0)
            self.renderer.update_scene(d, self.cam)
            self._marks(d, st)
            img = Image.fromarray(self.renderer.render())
            ImageDraw.Draw(img).text((img.width - 8 - 6 * len(name), 6), name, fill=(255, 255, 255))
            tiles.append(np.asarray(img))
        return np.concatenate(tiles, 1)

    def _marks(self, d: mujoco.MjData, st: dict) -> None:
        """Target sphere (find task) and contact dots, added to the scene of the current view."""
        scn, eye = self.renderer.scene, np.eye(3).ravel()
        marks = [(p, 0.006, (1, 0.1, 0.1, 1)) for p in st["pts"][st["pts_valid"]]]
        if self.env.task is None:
            target = int(st["active_body"][st["target_slot"]])
            radius = float(self.env.clouds[int(st["target_lib"]), :, :3].norm(dim=-1).max()) + 0.01
            marks.append((d.xpos[target], radius, TARGET_RGBA))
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
