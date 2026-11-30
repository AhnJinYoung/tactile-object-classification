"""Field view (tacfind/envs/field.py): one render model poses K worlds as grid cells in one scene."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

from tacfind.envs.bin_env import BinEnv  # noqa: E402
from tacfind.envs.field import FieldRenderer  # noqa: E402


def test_field_poses_every_cell(cfg):
    cfg.render.field.size = [160, 120]
    env = BinEnv(cfg, 4, history=30, device="cpu", seed=0)
    env.reset()
    field = FieldRenderer(env, cells=4)
    frame = field()
    assert frame.shape == (120, 160, 3) and frame.std() > 0
    scn = field.renderer.scene
    base = [np.array(scn.geoms[i].pos) for i in field.starts]  # the same fixed robot geom in every cell
    for k in range(4):
        assert np.allclose(base[k] - base[0], field.offset[k], atol=1e-4)
    field.close()
    env.sim.pool.shutdown()
