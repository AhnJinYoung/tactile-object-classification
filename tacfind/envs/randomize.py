"""Domain randomisation: per-world object mass, centre of mass, friction and tactile threshold, drawn at every reset.

Sits under `BinEnv._reset`. The physical parameters go to the backend as per-world model fields (`sim.set_model`;
MuJoCo Warp batches them with `put_model(batch_sizes)`); the tactile noise and threshold are applied in `tactile.py`.
Two options model what a real object may have and the uniform-density scan lacks (physics-gap checks,
`tacfind/diagnostics/physics_gap.py`; both off by default): `com_axis_shift` moves each object's centre of mass along
its longest extent by a fraction of its length - a number: that fraction, sign drawn per object and reset; a range
[lo, hi]: a fraction drawn uniformly in it per object and reset (`configs/physics/realistic.yaml`) - and
`friction_per_part` draws one friction factor per collision hull instead of one per object. Their draws come from a
separate generator, so the default draws are untouched (scenes still differ: the settled-state bank settles under the changed physics).
"""

import torch


class Randomizer:
    """Draws and applies per-world parameters around the model's nominal values.

    Args:
        env: the environment (uses its model, sim, object bodies, generator and `cfg.randomize`).
    """

    def __init__(self, env):
        self.env, self.cfg, m, dev = env, env.cfg.randomize, env.mjm, env.device
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
        f = env.fields  # per-world nominal values: each world holds its own objects (object_sets.py)
        self.mass0, self.inertia0, self.ipos0 = t(f["body_mass"]), t(f["body_inertia"]), t(f["body_ipos"])
        self.friction0, self.subtree0 = t(f["geom_friction"]), t(f["body_subtreemass"])  # (N, nbody / ngeom, ...)
        body = env.obj_body
        self.obj_geom = torch.isin(torch.as_tensor(m.geom_bodyid, device=dev), body)  # (ngeom,) object geoms
        self.geom_obj = torch.searchsorted(body, torch.as_tensor(m.geom_bodyid, device=dev).clamp(max=int(body.max())))
        n = env.n
        self.mass = self.mass0.clone()  # (N, nbody) current masses (parking weights use them)
        self.threshold = torch.full((n,), env.cfg.force_threshold, device=dev)  # (N,) tactile threshold, N
        self.shift = getattr(self.cfg, "com_axis_shift", 0.0)
        self.per_part = getattr(self.cfg, "friction_per_part", False)
        if self.shift or self.per_part:
            self.gen_gap = torch.Generator(dev).manual_seed(env.gen.initial_seed() + 7919)
            pts = env.clouds[env.lib_ids[env.world_objs], :, :3]  # (N, K, P, 3) surface points, body frame, m
            ext = pts.amax(2) - pts.amin(2)  # (N, K, 3) extents along the body axes
            self.long_axis = ext * torch.nn.functional.one_hot(ext.argmax(-1), 3)  # (N, K, 3) longest axis x length

    def apply(self, mask: torch.Tensor) -> None:
        """Draw new parameters for the worlds in `mask` (N,) and write them to the backend."""
        if not self.cfg.enabled:
            return
        env, c, n, k = self.env, self.cfg, self.env.n, len(self.env.obj_body)
        u = lambda *s: torch.rand(n, *s, generator=env.gen, device=env.device)
        body = env.obj_body
        scale = c.mass_scale[0] + (c.mass_scale[1] - c.mass_scale[0]) * u(k)  # (N, K_obj) per object body
        mass, inertia, ipos = (x.clone() for x in (self.mass0, self.inertia0, self.ipos0))
        mass[:, body] = self.mass0[:, body] * scale
        inertia[:, body] = self.inertia0[:, body] * scale[..., None]  # same shape, scaled mass
        ipos[:, body] = self.ipos0[:, body] + (u(k, 3) * 2 - 1) * c.com_offset
        fr = c.friction_scale[0] + (c.friction_scale[1] - c.friction_scale[0]) * u(k)
        fr_geom = fr[:, self.geom_obj[self.obj_geom]]  # (N, n_obj_geoms) the object's factor on each of its geoms
        thr = c.force_threshold[0] + (c.force_threshold[1] - c.force_threshold[0]) * u()
        if self.shift or self.per_part:
            g = lambda *s: torch.rand(n, *s, generator=self.gen_gap, device=env.device)
            if isinstance(self.shift, (int, float)):  # a fixed fraction, random sign
                frac = self.shift * torch.where(g(k) < 0.5, -1.0, 1.0)  # (N, K)
            else:  # a range: uniform fraction per object and reset
                frac = self.shift[0] + (self.shift[1] - self.shift[0]) * g(k)
            ipos[:, body] += frac[..., None] * self.long_axis
            part = c.friction_scale[0] + (c.friction_scale[1] - c.friction_scale[0]) * g(fr_geom.shape[1])
            fr_geom = part if self.per_part else fr_geom
        friction = self.friction0.clone()
        friction[:, self.obj_geom, 0] *= fr_geom  # sliding friction of object geoms
        subtree = self.subtree0.clone()
        subtree[:, body] = mass[:, body]  # objects are leaf bodies
        for name, value in (("body_mass", mass), ("body_subtreemass", subtree), ("body_inertia", inertia),
                            ("body_ipos", ipos), ("geom_friction", friction)):
            env.sim.set_model(mask, name, value)
        self.mass = torch.where(mask[:, None], mass, self.mass)
        self.threshold = torch.where(mask, thr, self.threshold)
