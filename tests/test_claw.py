"""Claw start posture and thumb ladder (v9): posture geometry, reset with a random aperture and no collisions, the
thumb posture regulariser, ladder rungs and budgets, thumb point scaling, init_from of a latest.pt checkpoint."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from test_clamp import X, clamp_env, reading, step

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.novelty import Novelty

NEG = [-1.0, 0, 0]


def pad_geometry(env, hand_q: np.ndarray) -> tuple[float, float, float, int]:
    """(least angle between the thumb pad normal and the index / middle pad normals (deg), pad gap (m), thumb pad
    height over the finger pads (m), hand self contacts) with the robot at home and the hand at `hand_q`."""
    m, d = env.mjm, mujoco.MjData(env.mjm)
    d.qpos[:] = env.qpos0.numpy()
    d.qpos[env.qadr[6:].numpy()] = hand_q
    mujoco.mj_forward(m, d)
    tips = [m.body(f"hand/right_{f}_DP").id for f in ("thumb", "index", "middle")]
    n = [d.xmat[b].reshape(3, 3)[:, 1] for b in tips]  # the pad faces +y of its distal phalanx
    p = [d.geom_xpos[g] for g in env.tactile.pad_geom[:3].tolist()]
    angle = min(np.degrees(np.arccos(np.clip(n[0] @ n[i], -1, 1))) for i in (1, 2))
    rel = p[0] - (p[1] + p[2]) / 2
    hand = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("hand/")}
    selfc = sum(d.contact.geom1[i] in hand and d.contact.geom2[i] in hand for i in range(d.ncon))
    return angle, float(np.linalg.norm(rel)), float(rel[2]), selfc


@pytest.fixture
def claw_env(cfg):
    cfg.task, cfg.start.random, cfg.start.hand_posture = "collect", True, "claw"
    env = BinEnv(cfg, 8, history=10, device="cpu", seed=0)
    yield env
    env.sim.pool.shutdown()


def test_claw_geometry(claw_env):
    c = claw_env.cfg.start.claw
    wide, narrow = np.array(c.wide), np.array(c.narrow)
    for a in np.linspace(0, 1, 5):
        angle, gap, dz, selfc = pad_geometry(claw_env, wide + a * (narrow - wide))
        assert angle >= 125 and 0.059 <= gap <= 0.091 and abs(dz) <= 0.016 and selfc == 0, (a, angle, gap, dz)
    open_angle, open_gap, *_ = pad_geometry(claw_env, np.zeros(22))
    assert open_gap > 0.13  # the flat open hand: thumb splayed far from the finger pads


def test_reset_applies_the_claw_with_variation_and_no_collision(claw_env):
    env = claw_env
    env.reset()
    c = env.cfg.start.claw
    wide, narrow = torch.tensor(c.wide), torch.tensor(c.narrow)
    hand = env.sim.qpos[:, env.qadr[6:]]
    a = ((hand - wide) @ (narrow - wide)) / (narrow - wide).square().sum()
    assert torch.allclose(hand, wide + a[:, None] * (narrow - wide), atol=1e-5) and ((a >= 0) & (a <= 1)).all()
    assert a.std() > 0.1 and torch.allclose(env.q_target[:, 6:], hand)
    for _ in range(3):  # the start and its first steps: the hand touches nothing (objects, table, itself)
        env.step(torch.zeros(env.n, 28))
        cc = env.sim.contacts()
        g = cc["geom"][cc["valid"]]
        is_hand = env.hand_geom
        assert not (is_hand[g[:, 0]] | is_hand[g[:, 1]]).any()


def test_thumb_regulariser(claw_env):
    env = claw_env
    env.cfg.collect.thumb = SimpleNamespace(w_touch=0.0, touch_budget=1.0, w_pinch=0.0, pinch_budget=1.0,
                                            w_oppose=-1.0, gap0=0.09)
    from tacfind.envs.collect import CollectTask
    task = CollectTask(env)
    touch, up, clamp = torch.zeros(env.n, 5, env.k, dtype=torch.bool), torch.zeros(env.n, env.k, dtype=torch.bool), \
        torch.zeros(env.n, env.k, dtype=torch.bool)
    env.reset()
    assert (task._ladder(touch, up, clamp)["r/thumb_pose"].abs() < 1e-4).all()  # the claw: no penalty
    env.cfg.start.hand_posture = "open"
    env.reset()
    splayed = task._ladder(touch, up, clamp)["r/thumb_pose"]
    assert (splayed < -0.04).all() and (splayed > -0.07).all()  # about 0.05 per step


def ladder_env():
    env, task = clamp_env(w_step=0.6)
    env.cfg.collect.thumb = SimpleNamespace(w_touch=0.1, touch_budget=0.1, w_pinch=0.3, pinch_budget=0.1,
                                            w_oppose=0.0, gap0=0.09)
    from test_collect import make
    t2 = make(env)
    t2.grab = task.grab
    t2.grab.carried[:] = False  # nothing carried: every rung is on the table
    return t2


def test_ladder_highest_rung_only_and_budgets():
    task = ladder_env()
    thumb, pinch, clamp = reading({0: (0, X)}), reading({0: (0, X), 1: (0, X)}), reading({0: (0, X), 1: (0, NEG)})
    pay = lambda r: {k: round(float(v[0]), 3) for k, v in step(task, r, 0.0).items()  # noqa: E731
                     if k in ("r/thumb_touch", "r/pinch", "r/clamp")}
    assert pay(thumb) == {"r/thumb_touch": 0.1, "r/pinch": 0.0, "r/clamp": 0.0}
    assert pay(pinch) == {"r/thumb_touch": 0.0, "r/pinch": 0.3, "r/clamp": 0.0}  # normals not opposed: a pinch
    assert pay(clamp) == {"r/thumb_touch": 0.0, "r/pinch": 0.0, "r/clamp": 0.6}
    assert pay(thumb)["r/thumb_touch"] == 0.1 and pay(thumb)["r/thumb_touch"] == 0.0  # budget: 2 steps
    assert pay(pinch)["r/pinch"] == 0.3 and pay(pinch)["r/pinch"] == 0.0
    assert pay(clamp)["r/clamp"] == 0.6 and pay(clamp)["r/clamp"] == 0.0
    out = step(task, pinch, 0.0)
    assert out["m/thumb_touch_frac"][0] == 1 and out["m/pinch_frac"][0] == 1 and out["m/pinch_frac"][1] == 0


def test_thumb_points_count_triple():
    """One object, two surface points: the thumb pad feels one, the index pad the other."""
    cloud = torch.tensor([[[0.0, 0, 0.01, 0, 0, 1], [0.05, 0, 0.01, 0, 0, 1]]])
    c = SimpleNamespace(novel_points=2, thumb_point_scale=3.0, cell_size=0.05, cell_height=0.02)
    sim = SimpleNamespace(xpos=torch.zeros(1, 2, 3), xmat=torch.eye(3).expand(1, 2, 3, 3),
                          geom_xpos=torch.ones(1, 5, 3))
    env = SimpleNamespace(cfg=SimpleNamespace(collect=c, coverage=SimpleNamespace(radius=0.01),
                                              zone=SimpleNamespace(size=[0.4, 0.4], center=[0.0, 0.0])),
                          n=1, k=1, device=torch.device("cpu"), clouds=cloud, slot_valid=torch.ones(1, 1, dtype=bool),
                          obj_body=torch.tensor([1]), active=torch.zeros(1, 1, dtype=torch.long), sim=sim,
                          lib_of=lambda b: b * 0, tactile=SimpleNamespace(pad_geom=torch.arange(5)), table_z=0.0)
    nov = Novelty(env)
    force, point = torch.zeros(1, 5, 1), torch.zeros(1, 5, 1, 3)
    force[0, :2, 0] = 1.0
    point[0, 0, 0], point[0, 1, 0] = torch.tensor([0.0, 0, 0.01]), torch.tensor([0.05, 0, 0.01])
    out = nov({"slot_force": force, "slot_point": point})
    assert out["new_points"].item() == 4  # 3 (thumb) + 1 (index)
    assert nov({"slot_force": force, "slot_point": point})["new_points"].item() == 0  # felt before


def test_init_from_a_latest_checkpoint(tmp_path):
    """init_from reads the full-state latest.pt (model + optimiser + counters) as well as the weights-only last.pt."""
    from test_train import make_cfg

    from tacfind.train.checkpoint import save_state
    from tacfind.train.logger import RunLogger
    from tacfind.train.trainer import Trainer
    cfg = make_cfg(tmp_path, "+experiment=collector")
    source = Trainer(cfg, None)
    opt = torch.optim.Adam(source.model.parameters())
    source.model.policy.actor[0].weight.sum().backward()
    opt.step()
    save_state(tmp_path / "latest.pt", model=source.model.state_dict(), optim=opt.state_dict(), stage="collector",
               iter=7, env_steps=123, time=4.5)
    source.env.sim.pool.shutdown()
    cfg = make_cfg(tmp_path, "+experiment=collector", f"init_from={tmp_path / 'latest.pt'}",
                   "+policy.reset_log_std=-1.0")
    tr = Trainer(cfg, RunLogger(cfg))
    assert torch.equal(tr.model.policy.actor[0].weight, source.model.policy.actor[0].weight)
    assert (tr.model.policy.log_std == -1.0).all() and tr.env_steps == 0  # weights only: a new run
    tr.env.sim.pool.shutdown()
