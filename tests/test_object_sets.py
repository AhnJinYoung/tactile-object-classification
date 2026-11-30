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
