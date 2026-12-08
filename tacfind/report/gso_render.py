"""Pictures of every Google Scanned Objects model for the report's GSO table (`tacfind.report.gso_catalogue` holds
the facts), in the YCB gallery's style (`tacfind.report.gallery`: same table, lights, grid paper, ruler, cameras and
flat-open Sharpa hand), so the two Objects-tab sections look alike. Runs where the dataset lives (the shared server).

    MUJOCO_GL=egl python -m tacfind.report.gso_render <data dir> <out dir> [workers]

Each object (`<data dir>/msj/models/<name>/`: textured visual mesh) stands in its scan pose (file frame, z up), its
lowest point on the table, without a physics drop (the collision pieces are not used here). Views per object, saved
as `<out dir>/<name>_<view>.webp` at the gallery's `THUMB` size: three-quarter (perspective), side (orthographic) and
the hand view (object next to the hand, from above, orthographic). Objects that fail to load are listed in
`<out dir>/failed.json`.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.scene import HAND, add_table, hand_spec
from tacfind.proc import set_title
from tacfind.report.gallery import HAND_GAP, QUALITY, SIZE, THUMB, add_scale, frame_views, hand_flat, ruler, shoot
from tacfind.report.gso_catalogue import read_obj

VIEWS = ("threequarter", "side", "hand")


def scene(cfg, model: Path, pos: np.ndarray, extent: float, at: np.ndarray, hand_pose: tuple | None) -> mujoco.MjModel:
    """Table, scale sheet and ruler around `at` (x, y), the textured scan as a fixed visual body at `pos` (m), the
    hand fixed at (pos, quat) when given, and one camera `view`."""
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = SIZE
    spec.visual.headlight.diffuse, spec.visual.headlight.ambient = [0.35] * 3, [0.25] * 3  # as the YCB gallery
    add_table(spec, cfg)
    add_scale(spec, at, cfg.table.top_z, *ruler(at, extent))
    mesh = spec.add_mesh(name="gso", file=str(model / "model.obj"))
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL  # visual only: open scans have no solid volume
    spec.add_texture(name="gso_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(model / "texture.png"))
    mat = spec.add_material(name="gso_mat")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "gso_tex"
    spec.worldbody.add_body(pos=pos).add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="gso", material="gso_mat",
                                              contype=0, conaffinity=0)
    if hand_pose is not None:
        spec.attach(hand_spec(cfg, REPO / cfg.assets), frame=spec.worldbody.add_frame(pos=hand_pose[0],
                                                                                     quat=hand_pose[1]), prefix=HAND)
    spec.worldbody.add_camera(name="view")
    return spec.compile()


def render(cfg, hand: tuple, model: Path, out: Path) -> None:
    """The `VIEWS` images of one model into `out`."""
    verts, _ = read_obj(model / "model.obj")
    at, top = np.asarray(cfg.zone.center, float), cfg.table.top_z
    extent = float(np.ptp(verts, 0).max())
    lo, hi = verts.min(0), verts.max(0)
    pos = np.array([at[0] - (lo[0] + hi[0]) / 2, at[1] - (lo[1] + hi[1]) / 2, top - lo[2]])
    wlo, whi = lo + pos, hi + pos
    (rx, ry), rh = ruler(at, extent)
    shots = {}
    m = scene(cfg, model, pos, extent, at, None)
    d = mujoco.MjData(m)
    views = frame_views(np.minimum(wlo, [rx, ry, top]), np.maximum(whi, [rx, ry, top + rh]))
    with mujoco.Renderer(m, SIZE[1], SIZE[0]) as r:
        for name in ("threequarter", "side"):
            shots[name] = shoot(m, d, r, views[name])
    rot, hverts, _ = hand
    shift = np.array([wlo[0] - HAND_GAP - hverts[:, 0].max(), (wlo[1] + whi[1]) / 2 - hverts[:, 1].mean(),
                      top + 5e-4 - hverts[:, 2].min()])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.ravel())
    mh = scene(cfg, model, pos, extent, at, (shift, quat))
    both = np.vstack([wlo, whi, hverts + shift])
    with mujoco.Renderer(mh, SIZE[1], SIZE[0]) as r:
        shots["hand"] = shoot(mh, mujoco.MjData(mh), r, frame_views(both.min(0), both.max(0))["top"])
    for name, img in shots.items():
        img.resize(THUMB, Image.LANCZOS).save(out / f"{model.name}_{name}.webp", quality=QUALITY, method=6)


def worker(names: list[str], data: Path, out: Path) -> dict[str, str]:
    """Render `names` (skipping those already rendered); returns {name: error} of the ones that fail."""
    set_title("gso_render")
    cfg = plain(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml"))
    hand, failed = hand_flat(cfg), {}
    for name in names:
        if all((out / f"{name}_{v}.webp").is_file() for v in VIEWS):
            continue
        try:
            render(cfg, hand, data / "msj" / "models" / name, out)
        except Exception as e:  # a broken model is reported, not fatal
            failed[name] = f"{type(e).__name__}: {e}"
    return failed


def render_all(data: Path, out: Path, workers: int = 8) -> dict[str, str]:
    """Render every model of the port into `out` with `workers` processes; writes and returns `failed.json`."""
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in (data / "msj" / "models").iterdir() if p.is_dir())
    with ProcessPoolExecutor(workers) as pool:
        parts = pool.map(worker, [names[k::workers] for k in range(workers)], [data] * workers, [out] * workers)
        failed = {k: v for part in parts for k, v in part.items()}
    (out / "failed.json").write_text(json.dumps(failed, indent=1))
    return failed


if __name__ == "__main__":
    set_title("gso_render")
    os.environ.setdefault("MUJOCO_GL", "egl")
    fails = render_all(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    print(f"rendered; {len(fails)} failed")
