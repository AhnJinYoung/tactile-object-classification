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
