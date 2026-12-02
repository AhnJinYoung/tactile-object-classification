"""v10: relaxed clamp, pregrasp start bank, tilted pre-pinch starts, success split by start kind."""

import math

import pytest
import torch

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.clamp import relaxed_clamp, tip_contacts
from tacfind.envs.pregrasp import PregraspBank
from tacfind.train.logger import rates

# geoms: 0 table, 1-2 objects 0-1, 3-7 distal segments' hulls thumb..pinky, 8-12 their pads
TIP = torch.tensor([-1, -1, -1, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
OBJ = torch.tensor([-1, 0, 1] + [-1] * 10)
PADS = torch.arange(8, 13)


def contacts(rows):
    """(geom0, geom1, normal geom0 -> geom1, force) rows of world 0."""
    frame = torch.zeros(len(rows), 3, 3)
    frame[:, 0] = torch.tensor([r[2] for r in rows])
    return {"world": torch.zeros(len(rows), dtype=torch.long), "geom": torch.tensor([r[:2] for r in rows]),
            "frame": frame, "force": torch.tensor([[r[3], 0.0, 0.0] for r in rows]),
            "valid": torch.ones(len(rows), dtype=torch.bool)}


def relaxed(rows, angle=100.0):
    return relaxed_clamp(*tip_contacts(contacts(rows), TIP, PADS, OBJ, torch.arange(2)[None], 2), angle)[0].tolist()


def test_relaxed_clamp():
    x, nx, y = [1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0]
    assert relaxed([(8, 1, x, 2.0), (1, 4, x, 2.0)]) == [True, False]  # thumb pad + index hull, opposed
    assert relaxed([(3, 1, x, 2.0), (1, 4, x, 2.0)]) == [False, False]  # both hulls: no pad
    assert relaxed([(8, 1, x, 2.0), (1, 9, nx, 2.0)]) == [False, False]  # same side (both push +x into the object)
    assert relaxed([(8, 1, x, 2.0), (2, 9, x, 2.0)]) == [False, False]  # thumb and index on different objects
    assert relaxed([(8, 1, x, 2.0), (9, 1, y, 2.0)]) == [False, False]  # 90 deg apart
    ang = math.radians(105)  # 105 deg apart: relaxed yes, strict (120) would say no
    assert relaxed([(8, 1, x, 2.0), (9, 1, [math.cos(ang), math.sin(ang), 0.0], 2.0)]) == [True, False]


@pytest.fixture
def pinch_env(cfg):
    from omegaconf import OmegaConf
    cfg.task, cfg.start.random, cfg.start.hand_posture, cfg.start.tilt_prob = "collect", True, "pinch", 1.0
    cfg.hand.coupling = "claw"
    cfg.start.pregrasp = OmegaConf.create(dict(enabled=True, steps=300, capture="pre", p_start=1.0, p_end=0.15, anneal=0.6,
                                               noise=0.0, max_table_depth=0.002, max_object_depth=0.005))
    env = BinEnv(cfg, 8, history=10, device="cpu", seed=0)
    yield env
    env.sim.pool.shutdown()


def test_tilted_pinch_starts_touch_nothing(pinch_env):
    env = pinch_env
    env.reset()
    rot, home = env.sim.site_xmat[:, env.tcp_site], torch.tensor([[-1.0, 0, 0], [0, 1, 0], [0, 0, -1]])
    tilt = torch.arccos(((home.T @ rot).diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2)
    assert (tilt > 0.8).all()  # every start tilted (tilt_prob 1): the palm turned toward the table
    cc = env.sim.contacts()
    g = cc["geom"][cc["valid"]]
    assert not (env.hand_geom[g[:, 0]] | env.hand_geom[g[:, 1]]).any()


@pytest.mark.parametrize("capture", ["pre", "touch"])
def test_pregrasp_bank_build_and_reset(pinch_env, capture):
    env = pinch_env
    env.cfg.start.pregrasp.capture = capture
    stats = PregraspBank(env, env.cfg.start.pregrasp).build()
    assert stats["kept"] > 0 and stats["kept"] + stats["table"] + stats["object"] + stats["moved"] == \
        stats["candidates"] and sum(stats["per_object"].values()) == stats["kept"]
    bank = env.pregrasp
    env.reset()
    assert env.from_pregrasp.all() == (bank.count[env.world_set] > 0).all()
    st = bank.state
    hand = env.sim.qpos[:, env.qadr[6:]]
    near = (hand[:, None] - st["hand"][None]).abs().amax(-1).amin(1)  # each world equals some stored state
    assert (near[env.from_pregrasp] < 1e-5).all()  # the stored joints (only the targets are coupled)
    bank.p = 0.0
    env.reset()
    assert not env.from_pregrasp.any()


def test_success_split_rates():
    s = {k: torch.tensor(v) for k, v in dict(episodes=4.0, steps=10.0, ret=0.0, success=2.0, wrong=0.0, len=1.0,
                                               contact=0.0, touch_target=0.0, grab=0.0).items()}
    s |= {"c/ep_pregrasp": torch.tensor(3.0), "c/succ_pregrasp": torch.tensor(2.0), "c/ep_search": torch.tensor(1.0),
          "c/succ_search": torch.tensor(0.0)}
    out = rates(s)
    assert abs(out["rollout/success_pregrasp"] - 2 / 3) < 1e-6 and out["rollout/success_search"] == 0
