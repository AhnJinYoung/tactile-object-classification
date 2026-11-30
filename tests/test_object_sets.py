"""Slot model (scene.py + object_sets.py): every training object is in some world's set, worlds hold the objects
their fields say, and resets place them on the table."""

import numpy as np
import torch

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.object_sets import draw_sets


def test_sets_cover_every_object():
    for seed in range(4):
        sets = draw_sets(40, 8, 5, seed)
        assert sorted(set(sets.ravel())) == list(range(40)) and all(len(set(s)) == 8 for s in sets)
    assert not np.array_equal(draw_sets(40, 8, 5, 0), draw_sets(40, 8, 5, 1))  # workers (seed + rank) differ


def test_worlds_hold_their_objects(cfg):
    e = BinEnv(cfg, 5, history=30, device="cpu", seed=0)
    assert sorted(set(e.object_sets.ravel())) == list(range(len(e.split_objects)))  # all 40 training objects
    assert e.mjm.nv == 28 + 6 * e.k  # only the slot bodies are simulated
    obs = e.reset()
    for i in range(e.n):  # slot body j of world i carries the meshes of its set's object j
        names = {e.sim.models[i].mesh(int(d)).name for d in e.sim.models[i].geom_dataid if d >= 0}
        assert all(f"lib{int(o)}_visual" in names for o in e.world_objs[i])
    lib = e.lib_of(e.active)
    assert torch.equal(lib, e.lib_ids[e.world_objs.gather(1, e.active)]) and e.slot_valid[:, 0].all()
    for _ in range(5):
        obs, *_ , info = e.step(torch.zeros(e.n, 28))
    assert torch.isfinite(obs["o"]).all() and (info["height"][e.slot_valid] > -0.01).all()  # resting on the table
    e.sim.pool.shutdown()


def test_every_library_hull_collides_like_the_full_model(cfg):
    """Every library hull mesh has convex-hull data (a mesh swapped into a slot needs it, else one-point contacts),
    and an object resting in a slot touches the table exactly as in a model that holds it directly."""
    import mujoco

    from tacfind.envs.bin_env import REPO, plain
    from tacfind.envs.object_sets import SLOT_FIELDS, object_rows, world_fields
    from tacfind.envs.objects import build_library, split_indices
    from tacfind.envs.scene import build_scene
    c = plain(cfg)
    lib = build_library(c.objects, REPO / c.assets)
    split = [lib[i] for i in split_indices(c.objects, "train")]
    slot = build_scene(c, REPO / c.assets, split, slots=8)
    hulls = [i for i in range(slot.nmesh) if "_hull" in slot.mesh(i).name]
    assert hulls and all(slot.mesh_graphadr[i] >= 0 and slot.mesh_polynum[i] > 0 for i in hulls)
    o = [s.family for s in split].index("rubiks_cube")  # not among the slots' start objects
    f = world_fields(slot, object_rows(REPO / c.assets, split, slot), np.array([[o, 0, 1, 2, 3, 4, 5, 6]]))
    for k in SLOT_FIELDS:
        getattr(slot, k)[:] = f[k][0]
    full = build_scene(c, REPO / c.assets, [split[o]])
    depth = []
    for m in (slot, full):
        d = mujoco.MjData(m)
        adr = m.jnt_qposadr[m.joint("obj0").id]
        d.qpos[adr:adr + 7] = [*c.zone.center, float(-split[o].cloud[:, 2].min()) + 0.002, 1, 0, 0, 0]
        for j in range(1, 8 if m is slot else 1):  # the other slot bodies hover (gravity cancelled)
            d.xfrc_applied[m.body(f"obj{j}").id, 2] = -m.body_mass[m.body(f"obj{j}").id] * m.opt.gravity[2]
        mujoco.mj_step(m, d, nstep=500)
        t = m.geom("table").id
        depth.append(sorted(round(-c_.dist, 4) for c_ in d.contact[:d.ncon] if t in c_.geom))
    assert depth[0] == depth[1] and max(depth[0]) < 0.001  # same contacts, sub-millimetre


def test_drawn_scan_and_hulls_coincide_with_the_plain_model(cfg):
    """Every training object in a slot: the physics model's hulls and visual scan, and the render model's painted
    scan, sit vertex for vertex where a model holding the object directly puts them (0.1 mm)."""
    import mujoco

    from tacfind.envs.bin_env import REPO, plain
    from tacfind.envs.object_sets import SLOT_FIELDS, object_rows, paint, world_fields
    from tacfind.envs.objects import build_library, split_indices
    from tacfind.envs.scene import build_scene
    c = plain(cfg)
    split = [o for i, o in enumerate(build_library(c.objects, REPO / c.assets)) if i in
             set(split_indices(c.objects, "train").tolist())]
    phys = build_scene(c, REPO / c.assets, split, slots=8)
    tex = build_scene(c, REPO / c.assets, split, slots=8, textured=True)
    rows = object_rows(REPO / c.assets, split, phys)

    def verts(m):
        d = mujoco.MjData(m)
        adr, body = m.jnt_qposadr[m.joint("obj0").id], m.body("obj0").id
        d.qpos[adr:adr + 7] = [-0.6, 0.0, 0.1, 0.9238795, 0.3826834, 0.0, 0.0]  # tilted 45 deg
        mujoco.mj_kinematics(m, d)
        out = []
        for g in range(m.body_geomadr[body], m.body_geomadr[body] + m.body_geomnum[body]):
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            out.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        return out

    for o, obj in enumerate(split):
        f = world_fields(phys, rows, np.array([[o, *[x for x in range(len(split)) if x != o][:7]]]))
        for k in SLOT_FIELDS:
            getattr(phys, k)[:] = f[k][0]
        paint(tex, f, 0)
        ref = verts(build_scene(c, REPO / c.assets, [obj]))
        for got in (verts(phys), verts(tex)):
            assert all(np.abs(a - b).max() < 1e-4 for a, b in zip(got, ref)), obj.family
