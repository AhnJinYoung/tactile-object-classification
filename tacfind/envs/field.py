"""Field view: many worlds of a `BinEnv` in one rendered scene, robot cells on a grid over a checker floor, seen
from one wide perspective camera (optionally orbiting), as in the many-robot views of batched simulators. Rendering
only: the physics stays in the batched sim.

One render model (the textured slot scene with the field extras, `scene.build_scene(field=True)`) serves every cell:
for cell k, world k's objects are painted in (`BinEnv.paint`) and its qpos posed, `mjv_addGeoms` appends that cell's
geoms to the shared scene, and they are shifted to the cell's place on the grid. The floor (geom group 4) is drawn
once. Complements the three-view per-world videos (`render.py`), which stay.
"""

import math

import mujoco
import numpy as np

from tacfind.envs.scene import build_scene


class FieldRenderer:
    """Renders worlds 0..cells-1 of `env` as a grid of robot cells (`env.cfg.render.field`: cells, size, spacing,
    elevation, orbit_deg_per_frame).

    Args:
        env: the environment. cells: number of worlds shown (None: the config value).
    """

    def __init__(self, env, cells: int | None = None):
        fc = env.cfg.render.field
        self.env, self.cfg, self.cells = env, fc, min(cells or fc.cells, env.n)
        self.model = build_scene(env.cfg, env.root, env.split_objects, textured=True, slots=env.k, field=True)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, fc.size[1], fc.size[0], max_geom=400 * self.cells + 1000)
        self.side = math.ceil(math.sqrt(self.cells))
        k = np.arange(self.cells)
        self.offset = np.stack([-(k // self.side) * fc.spacing[0], (k % self.side) * fc.spacing[1],
                                np.zeros(self.cells)], 1)  # rows away from the camera, columns sideways, m
        self.cam, self.frame = mujoco.MjvCamera(), 0
        self.cam.lookat[:] = self.offset.mean(0) + [-0.4, 0.0, 0.3]  # the field's centre, at table height
        self.cam.distance = fc.distance_per_cell * self.side + 1.5  # the near rows fill the frame, far ones recede
        self.cam.elevation = fc.elevation
        self.opt_floor, self.opt_cell = mujoco.MjvOption(), mujoco.MjvOption()
        self.opt_floor.geomgroup[4] = 1  # the floor: once, with cell 0
        self.pert = mujoco.MjvPerturb()
        self.model.stat.extent = 0.6 * self.side * max(fc.spacing)  # shadow-map volume of the directional light

    def __call__(self) -> np.ndarray:
        """RGB frame (H, W, 3) uint8 of the current states of worlds 0..cells-1."""
        m, d, scn = self.model, self.data, self.renderer.scene
        self.cam.azimuth = 150.0 + self.cfg.orbit_deg_per_frame * self.frame
        self.frame += 1
        for k in range(self.cells):
            self.env.paint(m, k)
            d.qpos[:] = self.env.sim.qpos[k].detach().cpu().numpy()
            parked = self.env.obj_qadr[self.env.active[k][~self.env.slot_valid[k]]].cpu().numpy()
            d.qpos[parked + 2] = self.env.cfg.floor_z - 0.5  # parked bodies out of sight, under the floor (not far:
            # a deep shadow-map depth range speckles the floor)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
            start = 0 if k == 0 else scn.ngeom
            self.starts = [] if k == 0 else self.starts
            if k == 0:
                self.renderer.update_scene(d, self.cam, self.opt_floor)
                floor = [i for i in range(scn.ngeom) if scn.geoms[i].category == mujoco.mjtCatBit.mjCAT_STATIC
                         and scn.geoms[i].type == mujoco.mjtGeom.mjGEOM_PLANE]
            else:
                mujoco.mjv_addGeoms(m, d, self.opt_cell, self.pert, mujoco.mjtCatBit.mjCAT_ALL, scn)
            mine = [i for i in range(start, scn.ngeom) if not (k == 0 and i in floor)]
            self.starts.append(mine[0])  # first geom of each cell (tests)
            for i in mine:
                scn.geoms[i].pos[:] += self.offset[k]
        sun = scn.lights[1] if scn.nlight > 1 else scn.lights[0]  # the model's top light (after the headlight)
        sun.pos[:] = self.offset.mean(0) + [0.0, 0.0, 6.0]
        sun.dir[:] = [0.25, -0.15, -1.0] / np.linalg.norm([0.25, -0.15, -1.0])
        sun.type, sun.castshadow = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, 1  # one shadow-casting sun for the field
        return self.renderer.render()

    def close(self) -> None:
        self.renderer.close()
