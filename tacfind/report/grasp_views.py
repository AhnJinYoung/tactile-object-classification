"""Hold-moment images for the object gallery: the scripted lift's final state (UR10e + Sharpa Wave holding the object,
`tacfind/envs/lift_variants.py`) rendered from several cameras. Real simulation states only: the qpos stored at the
end of the hold of the first successful trial, replayed into the textured twin of the same scene model.
"""

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from tacfind.envs.bin_env import REPO
from tacfind.envs.scene import build_scene

SIZE = (480, 360)  # width, height, px
# view: (azimuth deg, elevation deg, distance m, look-at offset from the held object m (base frame)) of a free camera
VIEWS = {
    "grasp_side": (90.0, -10.0, 0.38, (0.0, 0.0, 0.03)),    # from -y: the hand and the object side on
    "grasp_front": (0.0, -15.0, 0.38, (0.0, 0.0, 0.03)),    # from -x, the far side of the table: palm and thumb
    "grasp_wide": (60.0, -20.0, 1.6, (0.3, 0.0, 0.1)),      # the arm from its base to the hand, and the table
}
LABELS = {"grasp_side": "Held: close-up from the side", "grasp_front": "Held: close-up facing the palm",
          "grasp_wide": "Held: the arm and the table"}


def render_hold(cfg, obj, qpos: list[float], out: Path, quality: int) -> list[str]:
    """Render the hold state `qpos` (nq,) of `obj` from every view into `out/<name>_<view>.webp` (the offscreen
    buffer is `render.width` x `render.height`, at least `SIZE`).

    Returns:
        The views written, in `VIEWS` order.
    """
    m = build_scene(cfg, REPO / cfg.assets, [obj], textured=True)
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    held = d.xpos[m.body("obj0").id].copy()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    with mujoco.Renderer(m, SIZE[1], SIZE[0]) as r:
        for view, (az, el, dist, offset) in VIEWS.items():
            cam.lookat[:] = held + np.asarray(offset)
            cam.azimuth, cam.elevation, cam.distance = az, el, dist
            r.update_scene(d, camera=cam)
            Image.fromarray(r.render()).save(out / f"{obj.family}_{view}.webp", quality=quality, method=6)
    return list(VIEWS)
