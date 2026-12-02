"""v11 grab primitive (control/grab.py): fist geometry, blocked digits stop and squeeze, opening, held-tight
detection, the pregrasp timeout and the trainer with the grab hand."""

import itertools
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from tacfind.control.grab import DIGITS, GrabHand
from tacfind.envs.bin_env import BinEnv
from tacfind.envs.clamp import held_tight, part_contacts


def grab_cfg(**kw):
    c = OmegaConf.load("configs/env/bin.yaml").hand.grab
    return SimpleNamespace(**(dict(OmegaConf.to_container(c)) | kw))


def test_fist_geometry(cfg):
    """At s = 1 without an object the fingertips reach the palm region, the thumb lies across the fingers and no two
    non-adjacent hand links interpenetrate."""
    env = BinEnv(cfg, 1, history=10, device="cpu", seed=0)
    m, d = env.mjm, mujoco.MjData(env.mjm)
    d.qpos[:] = env.qpos0.numpy()
    d.qpos[env.qadr[6:].numpy()] = cfg.hand.grab.closed
    mujoco.mj_forward(m, d)
    geom = lambda n: m.geom(n).id  # noqa: E731
    dist = lambda a, b: mujoco.mj_geomDistance(m, d, a, b, 0.2, None)  # noqa: E731
    palm = geom("hand/right_hand_C_MC")
    for f in ("index", "middle", "ring", "pinky"):
        assert dist(geom(f"hand/right_{f}_DP"), palm) < 0.025
    across = min(dist(geom("hand/right_thumb_DP"), geom(f"hand/right_{f}_{s}")) for f in ("index", "middle")
                 for s in ("PP", "MP", "DP"))
    assert across < 0.025  # the thumb ends across the fingers, not splayed
    hand = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("hand/") and m.geom_contype[g]]
    body, parent = m.geom_bodyid, m.body_parentid
    pen = min(dist(a, b) for a, b in itertools.combinations(hand, 2)
              if body[a] != body[b] and parent[body[a]] != body[b] and parent[body[b]] != body[a])
    assert pen > -0.001
    env.sim.pool.shutdown()


def test_blocked_digit_squeezes_others_close_opening_releases():
    g = GrabHand(grab_cfg(rate=0.5), 1, "cpu")
    close = torch.ones(1, 22)
    q = g.posture(torch.tensor([0.0]))
    force = torch.zeros(1, 5)
    force[0, 1] = 5.0  # the index finger is blocked by an object
    t = g(close, q, force)  # s: 0 -> 0.5
    want = g.posture(torch.tensor([0.5]))
    idx = list(DIGITS[1])
    lead = (g.dir * (t - q))[0, idx]
    assert torch.all(lead <= g.lead + 1e-6) and torch.all(lead >= 0)  # bounded squeeze past the measured joints
    others = [j for k, d in enumerate(DIGITS) if k != 1 for j in d]
    assert torch.allclose(t[0, others], want[0, others])  # the free digits keep closing
    assert g.blocked[0].tolist() == [False, True, False, False, False]
    t = g(-close, q, force)  # opening: never limited
    assert g.s.item() == 0.0 and torch.allclose(t, g.posture(torch.tensor([0.0])))


def test_held_tight_on_constructed_contacts():
    # geoms: 0 table, 1 object, 2 thumb link, 3 finger link, 4 palm
    group, obj = torch.tensor([-1, -1, 0, 1, 2]), torch.tensor([-1, 0, -1, -1, -1])
    def tight(rows):
        frame = torch.zeros(len(rows), 3, 3)
        frame[:, 0] = torch.tensor([r[2] for r in rows])
        c = {"world": torch.zeros(len(rows), dtype=torch.long), "geom": torch.tensor([r[:2] for r in rows]),
             "frame": frame, "force": torch.tensor([[2.0, 0, 0]] * len(rows)),
             "valid": torch.ones(len(rows), dtype=torch.bool)}
        return held_tight(*part_contacts(c, group, 3, obj, torch.zeros(1, 1, dtype=torch.long), 1), 100.0)[0, 0].item()
    x, nx, y = [1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0]
    assert tight([(2, 1, x), (1, 3, x)])  # thumb pushes +x, fingers push -x: squeezed
    assert tight([(4, 1, x), (1, 3, x)])  # palm against fingers: squeezed
    assert not tight([(2, 1, x), (3, 1, x)])  # both push +x: no opposition
    assert not tight([(2, 1, x), (1, 3, y)])  # 90 deg
    assert not tight([(2, 1, x)])  # one group only


def test_pregrasp_timeout_and_grab_reset(cfg):
    from tacfind.envs.pregrasp import PregraspBank
    cfg.task, cfg.start.random, cfg.hand.mode, cfg.start.pregrasp_timeout = "collect", True, "grab", 0.2
    cfg.start.pregrasp = OmegaConf.create(dict(enabled=True, steps=200, capture="pre", p_start=1.0, p_end=1.0,
                                               anneal=0.6, noise=0.0, max_table_depth=0.002, max_object_depth=0.005))
    env = BinEnv(cfg, 6, history=10, device="cpu", seed=0)
    PregraspBank(env, env.cfg.start.pregrasp).build()
    env.reset()
    assert torch.allclose(env.sim.qpos[:, env.qadr[6:]], env.grab.open.expand(6, -1))  # open hand, from pregrasp too
    pg = env.from_pregrasp.clone()
    for _ in range(4):
        _, _, done, info = env.step(torch.zeros(6, 28))
    assert pg.any() and done[pg].all() and info["timeout"][pg].all()  # 0.2 s = 4 steps
    env.sim.pool.shutdown()


def test_trainer_with_the_grab_hand(tmp_path):
    """+experiment=blind_grab_lift on the CPU: the 28-dim action is stored, the log-probability at acting equals the
    update's, the grab metrics are logged."""
    from test_train import make_cfg

    from tacfind.networks.model import Percept
    from tacfind.train.logger import RunLogger
    from tacfind.train.stages import parse_stages
    from tacfind.train.trainer import Trainer
    cfg = make_cfg(tmp_path, "+experiment=blind_grab_lift", "init_from=null", "env.start.pregrasp.enabled=false")
    tr = Trainer(cfg, RunLogger(cfg))
    stage = parse_stages(cfg.train, tr.model, cfg.optim)[0]
    sums = tr.collect(stage, 0)
    assert {"m/grip_mean", "m/digit_force_mean", "c/lift_clamped"} <= set(sums)
    t, n = torch.arange(cfg.rollout_steps).repeat_interleave(2), torch.arange(2).repeat(cfg.rollout_steps)
    with torch.no_grad():
        w = tr.buf.window(t, n)
        z = tr.model.touch_encoder(w["obs_hist"], w["hist_mask"])
        zero = torch.zeros_like(z)
        dist, _, _ = tr.model.act(w["obs_hist"], Percept(z, zero, zero[:, 0], zero), w["priv"])
    assert tr.buf.step["action"].shape[-1] == 28
    assert torch.allclose(dist.log_prob(tr.buf.step["action"][t, n]).sum(-1), tr.buf.step["logp"][t, n], atol=1e-3)
    tr.env.sim.pool.shutdown()
