"""Freer hand (v36): soft finger coupling (control/coupling.py), palmar contacts and the stable-carry rule (envs/palmar.py),
any-side squeeze (envs/grip.py), posture penalty (envs/posture.py), and the presets."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from test_grip import GRIP, grip_env, pinch

from tacfind.control.coupling import FLEX, PINNED, couple, deviation, project
from tacfind.envs.bin_env import BinEnv, plain
from tacfind.envs.grip import Grip
from tacfind.envs.palmar import Palmar, Stable
from tacfind.envs.posture import posture_parts
from tacfind.envs.scene import build_scene

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BIN = plain(OmegaConf.load(CONFIGS / "env" / "bin.yaml"))
FLEX_COLS, PIN_COLS = torch.tensor(FLEX) + 6, torch.tensor(PINNED) + 6
PIN = torch.tensor([0.0, 0.0, 0.0, 0.1, 0.0])


# --------------------------------------------------------------------------------------------------- finger contact --
@pytest.mark.parametrize("solid", [False, True])
def test_fingers_pass_through_each_other_only_without_self_contact(solid):
    cfg = plain(OmegaConf.load(CONFIGS / "env" / "bin.yaml"))
    cfg.contact, cfg.hand.self_contact = "stiff", solid
    m = build_scene(cfg, CONFIGS.parent / cfg.assets, [])
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert d.ncon == 0  # the straight hand touches nothing
    act = [m.actuator(i).name.split("/")[-1] for i in range(m.nu)]
    d.ctrl[:6] = d.qpos[:6]
    squeeze = {"index_MCP_AA": 0.2, "middle_MCP_AA": -0.2}  # tilt the two fingers towards each other
    for i, n in enumerate(act):
        d.ctrl[i] = next((q for k, q in squeeze.items() if k in n), d.ctrl[i])
    mujoco.mj_step(m, d, nstep=500)
    closed = sum(abs(d.joint(f"hand/right_{k}").qpos[0]) for k in squeeze)
    assert (closed < 0.3) == solid, closed  # commanded: 0.4 rad together
    assert not solid or (d.ncon > 0 and d.contact.dist.min() > -0.002)


# ---------------------------------------------------------------------------------------------------- soft coupling --
def test_range_zero_is_the_claw_and_a_wide_range_changes_nothing():
    x = torch.randn(50, 28)
    assert torch.equal(project(x, 0.0, 0.0, PIN), couple(x, PIN))
    assert torch.allclose(project(x, 99.0, 99.0, PIN), x, atol=1e-6)
    assert torch.allclose(project(x, *deviation(x, PIN), PIN), x, atol=1e-6)  # exactly its own deviations: kept


def test_projection_respects_the_ranges_and_the_limits():
    g = torch.Generator().manual_seed(0)
    lo, hi = torch.full((28,), -1.0), torch.full((28,), 2.0)
    lo[FLEX_COLS], hi[FLEX_COLS] = torch.tensor([-0.175, 0.0, 0.0])[:, None], torch.tensor([1.571, 1.745, 1.396])[:, None]
    lo[PIN_COLS], hi[PIN_COLS] = torch.tensor([-0.35, -0.35, -0.35, 0.0, -0.35]), torch.tensor([0.35] * 3 + [0.26, 0.35])
    x = lo + (hi - lo) * torch.rand(500, 28, generator=g)
    y = project(x, 0.3, 0.05, PIN)
    assert (y >= lo - 1e-6).all() and (y <= hi + 1e-6).all()
    assert ((y - x.clone().index_put_((torch.arange(500)[:, None, None], FLEX_COLS), x[:, FLEX_COLS].mean(
        -1, keepdim=True).expand(-1, -1, 4)))[:, FLEX_COLS].abs() <= 0.3 + 1e-6).all()
    assert ((y[:, PIN_COLS] - PIN).abs() <= 0.05 + 1e-6).all()
    other = [j for j in range(28) if j not in FLEX_COLS.flatten().tolist() + PIN_COLS.tolist()]
    assert torch.equal(y[:, other], x[:, other])  # arm and thumb untouched


@pytest.fixture
def soft_env(cfg):
    cfg.task, cfg.hand.coupling = "collect", "soft"
    env = BinEnv(cfg, 2, history=4, device="cpu", seed=0)
    env.reset()
    yield env
    env.sim.pool.shutdown()


def test_env_opens_the_ranges_and_keeps_a_start_pose(soft_env):
    env, a = soft_env, torch.zeros(2, 28)
    a[:, FLEX_COLS[0, 0]], a[:, PIN_COLS[0]] = 1.0, 1.0  # only the index bends and spreads
    env.free_share = 0.0
    for _ in range(5):
        env.step(a)
        assert torch.allclose(env.q_target, couple(env.q_target, 0.0), atol=1e-6)
    env.free_share = 1.0
    for _ in range(12):
        env.step(a)
    flex, spread = deviation(env.q_target)
    assert (flex[:, 0, 0] > 0.2).all() and (flex <= 0.6 + 1e-5).all()
    assert (spread[:, 0] > 0.15).all() and (spread <= 0.2 + 1e-5).all()
    # world 0 starts with the ring and pinky curled 1 rad more than index and middle, world 1 keeps its episode
    hand = torch.zeros(2, 22)
    hand[:, [13, 18]] = 1.0
    env.free_share, before = 0.0, env.free_floor[0].clone()
    pose = env._obj_rows(env.sim.qpos, env.obj_qadr, 7)
    env._set(torch.tensor([True, False]), pose, None, hand)
    env.sim.forward()  # as `_reset` does
    assert env.free_floor[0][0, 0, 0] == pytest.approx(0.5) and torch.equal(env.free_floor[0][1], before[1])
    for _ in range(3):
        env.step(torch.zeros(2, 28))
    assert torch.allclose(env.q_target[0, 6:], hand[0], atol=1e-5)  # not pulled back to the jaw


# --------------------------------------------------------------------------------- palmar contacts and the stable rule --
@pytest.fixture(scope="module")
def hand():
    """A real scene for the hand's geometry (one CPU world); tests replace its contacts."""
    c = OmegaConf.load(CONFIGS / "env" / "bin.yaml")
    if not (CONFIGS.parent / "third_party" / "sharpa").is_dir():
        pytest.skip("robot assets missing")
    c.sim, c.bank_size, c.task = "cpu", 2, "collect"
    env = BinEnv(c, 1, history=4, device="cpu", seed=0)
    env.reset()
    yield env
    env.sim.pool.shutdown()


def test_palmar_is_where_flexion_moves_a_link_and_where_the_pads_sit(hand):
    m, d, dirs = hand.mjm, mujoco.MjData(hand.mjm), Palmar(hand).direction.numpy()
    q0 = hand.qpos0.numpy()
    checked = 0
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        for link in ("MC", "PP", "MP", "DP"):
            name = f"hand/right_{finger}_{link}"
            if name not in [m.body(b).name for b in range(m.nbody)] or name.endswith("pinky_MC"):
                continue
            body, bend = m.body(name).id, ["CMC_FE"] if link == "MC" else ["MCP_FE", "PIP", "IP", "DIP"]
            tip = {}
            for step in (0.0, 0.01):
                d.qpos[:] = q0
                for j in bend:
                    joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"hand/right_{finger}_{j}")
                    if joint >= 0:
                        d.qpos[m.jnt_qposadr[joint]] = step
                mujoco.mj_kinematics(m, d)
                tip[step] = d.xpos[body] + d.xmat[body].reshape(3, 3) @ [0.03, 0, 0]
            d.qpos[:] = q0
            mujoco.mj_kinematics(m, d)
            move = tip[0.01] - tip[0.0]
            assert move @ (d.xmat[body].reshape(3, 3) @ dirs[body]) > 0.9 * np.linalg.norm(move), name
            checked += 1
    assert checked == 15
    for g in hand.tactile.pad_geom.tolist():  # area-weighted normal of the pad's outer faces (off the finger's axis)
        mesh, rot = m.geom_dataid[g], np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[g])
        v = m.mesh_vert[m.mesh_vertadr[mesh]:][:m.mesh_vertnum[mesh]] @ rot.reshape(3, 3).T + m.geom_pos[g]
        f = m.mesh_face[m.mesh_faceadr[mesh]:][:m.mesh_facenum[mesh]]
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        outer = n[(v[f].mean(1)[:, 1] > 0.003) & (n[:, 1] > 0)].sum(0)
        assert outer @ dirs[m.geom_bodyid[g]] > 0.9 * np.linalg.norm(outer)
    root = hand.sim.xmat[0, hand.hand_root][:, 0]
    pinky = m.body("hand/right_pinky_MC").id
    assert torch.allclose(hand.sim.xmat[0, pinky] @ torch.tensor(dirs[pinky]), root, atol=0.05)


def link_geom(env, finger, link):
    body = env.mjm.body(f"hand/right_{finger}_{link}").id if finger else env.hand_root
    return next(g for g in range(env.mjm.ngeom) if env.mjm.geom_bodyid[g] == body and env.hand_geom[g])


def contacts_on_slot0(env, rows):
    """Contact list of (finger, link, normal link -> object in the link's own frame or "palmar", force N)."""
    dirs, obj = Palmar(env).direction, int((env.tactile.obj_of_geom == int(env.active[0, 0])).nonzero()[0])
    frame, geoms = torch.zeros(len(rows), 3, 3), []
    for i, (finger, link, normal, _) in enumerate(rows):
        g = link_geom(env, finger, link)
        body = int(env.mjm.geom_bodyid[g])
        local = dirs[body] if normal == "palmar" else torch.tensor(normal)
        frame[i, 0] = env.sim.xmat[0, body] @ local
        geoms.append((g, obj) if i % 2 else (obj, g))  # both geom orders
        frame[i, 0] *= 1 if i % 2 else -1
    return {"world": torch.zeros(len(rows), dtype=torch.long), "geom": torch.tensor(geoms), "pos": torch.zeros(
        len(rows), 3), "frame": frame, "force": torch.tensor([[r[3], 0.0, 0.0] for r in rows]),
        "valid": torch.ones(len(rows), dtype=torch.bool)}


SIDE_PP, SIDE_MP = [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]  # sideways in a proximal / middle link's frame
GRASPS = {
    "thumb pinch": ([("thumb", "DP", "palmar", 5.0), ("index", "DP", "palmar", 5.0)], True),
    "palm grasp": ([("", "", "palmar", 6.0), ("index", "MP", "palmar", 3.0), ("ring", "MP", "palmar", 3.0)], True),
    "hanging handle": ([("index", "MP", "palmar", 2.0), ("middle", "PP", "palmar", 2.0)], True),
    "handle rubbing a side": ([("index", "MP", "palmar", 4.0), ("middle", "PP", SIDE_PP, 1.0)], True),
    "wedge": ([("index", "PP", SIDE_PP, 5.0), ("middle", "PP", [0.0, -1.0, 0.0], 5.0)], False),
    "wedge at the middle links": ([("index", "MP", SIDE_MP, 5.0), ("middle", "MP", [0.0, 0, -1.0], 5.0)], False),
    "back of the finger": ([("index", "MP", [0.0, -1.0, 0.0], 5.0)], False),
    "no contact": ([("index", "MP", "palmar", 0.0)], False)}


@pytest.mark.parametrize("name", GRASPS)
def test_stable_rule(hand, monkeypatch, name):
    rows, want = GRASPS[name]
    monkeypatch.setattr(hand.sim, "contacts", lambda c=contacts_on_slot0(hand, rows): c)
    palmar, stable = Palmar(hand), Stable(hand, BIN.collect.clamp)
    for _ in range(3):
        stable.update(palmar())
    assert bool(stable.ok()[0, 0]) == want
    assert not stable.ok()[0, 1:].any()


def test_a_slipping_object_is_not_stable_and_one_bad_step_does_not_flicker(hand, monkeypatch):
    pinch_c, side_c = (contacts_on_slot0(hand, GRASPS[k][0]) for k in ("thumb pinch", "wedge"))
    now, pos = [pinch_c], hand.sim.xpos.clone()
    monkeypatch.setattr(hand.sim, "contacts", lambda: now[0])
    monkeypatch.setattr(hand.sim, "xpos", pos)
    palmar, stable = Palmar(hand), Stable(hand, BIN.collect.clamp)
    body = int(hand.obj_body[hand.active[0, 0]])

    def go(speed, c=pinch_c):  # the object moves at `speed` m/s in the hand for one control step
        now[0] = c
        pos[0, body, 2] += speed * 0.05
        stable.update(palmar())
        return bool(stable.ok()[0, 0])

    assert all(go(0.0) for _ in range(10))
    assert go(0.15) and go(0.0) and go(0.0, side_c) and go(0.0)  # one step of slip, one of sideways force
    assert not all(go(0.15) for _ in range(10)) and not go(0.15)
    stable.slip[:], stable.total[:] = torch.nan, torch.nan
    stable.reset(torch.tensor([True]))
    pos[0, body, 2] += 1.0  # the next episode's pose is not a slip
    assert go(0.0) and torch.isfinite(stable.slip).all()


def test_stable_level_in_the_env(cfg):
    """A real scene: the level runs end to end, rung 3 and the carried rule both reach the reward and the logs."""
    cfg.task, cfg.hand.coupling = "collect", "soft"
    cfg.collect.clamp.merge_with(dict(enabled=True, level="stable", w_step=0.6))
    cfg.collect.grip.merge_with(dict(enabled=True, sides="any"))
    cfg.collect.posture.w = -0.2
    env = BinEnv(cfg, 2, history=4, device="cpu", seed=0)
    env.reset()
    g = torch.Generator().manual_seed(0)
    for _ in range(10):
        _, reward, _, info = env.step(torch.rand(2, 28, generator=g) * 2 - 1)
        assert torch.isfinite(reward).all() and not info["bad"].any()
        assert {"r/posture", "m/pose_odd_frac", "m/nonpalmar_frac", "c/lift_clamped"} <= set(info)
        assert (info["r/posture"] <= 0).all() and (info["r/posture"] >= -0.6).all()
    env.sim.pool.shutdown()


# ------------------------------------------------------------------------------------------------- grip sides, posture --
def raw(rows, sides):
    env = grip_env(rows)
    pads = torch.zeros(1, 5, 1)
    for geom, _, _, f in rows:
        if geom < 7:
            pads[0, geom - 2, 0] += f
    return Grip(env, SimpleNamespace(**(vars(GRIP) | {"sides": sides}))).measure(pads)["raw"].item()


def test_any_side_squeezes_but_a_wedge_between_fingers_does_not():
    wedge = [(3, [0.0, -0.01, 0.0], [0.0, -1.0, 0.0], 6.0), (4, [0.0, 0.01, 0.0], [0.0, 1.0, 0.0], 6.0)]
    palm = [(7, [-0.01, 0.0, 0.0], [-1.0, 0, 0], 6.0), (3, [0.01, -0.01, 0.0], [1.0, 0, 0], 3.0),
            (4, [0.01, 0.01, 0.0], [1.0, 0, 0], 3.0)]
    assert raw(wedge, "any") == pytest.approx(0.0, abs=1e-6)
    assert raw(palm, "thumb") == 0.0 and raw(palm, "any") > 0.9  # fingers against the palm, no thumb
    assert raw(pinch([1, 2]), "any") == pytest.approx(raw(pinch([1, 2]), "thumb"), rel=1e-5)
    assert GRIP.sides == "thumb"


def test_posture_parts():
    q = torch.zeros(6, 28)
    mcp, pip = FLEX_COLS[0], FLEX_COLS[1]
    q[1, mcp] = 1.5  # all fingers bent the same: normal
    q[2, mcp[3]], q[2, pip[3]] = 0.6, 0.6  # pinky 1.2 rad more than the ring finger
    q[3, mcp[0]] = 2.4  # far beyond: capped at 1
    q[4, mcp[2]] = -0.1125  # ring finger half way from the limit of -0.05 to the joint limit
    q[5, mcp] = -0.04
    out = posture_parts(q, torch.tensor([0.0, 5.0, 50.0, 0, 0, 0]), -0.175, BIN.collect.posture)
    assert out["gap"].tolist() == pytest.approx([0, 0, 0.5, 1, 0, 0], abs=1e-5)
    assert out["back"].tolist() == pytest.approx([0, 0, 0, 0, 0.5, 0], abs=1e-5)
    assert out["nonpalmar"].tolist() == pytest.approx([0, 0.5, 1, 0, 0, 0])


# ------------------------------------------------------------------------------------------------- defaults and presets --
def test_defaults_are_off(cfg):
    """With the defaults the new options change neither the reward nor the targets, and only add two metrics."""
    assert (cfg.hand.coupling, cfg.collect.clamp.level, cfg.collect.grip.sides, cfg.collect.posture.w) == (
        "none", "strict", "thumb", 0.0)
    cfg.task = "collect"
    old = cfg.copy()
    for node, keys in ((old.hand, ["free"]), (old.collect, ["posture"]), (old.collect.grip, ["sides"]),
                       (old.collect.clamp, ["palmar_share", "slip_max", "smooth"])):
        for k in keys:  # an older run's config: the keys do not exist
            del node[k]
    for coupling, level in (("none", "strict"), ("claw", "relaxed")):
        envs = []
        for c in (cfg, old):
            c.hand.coupling = coupling
            c.collect.clamp.merge_with(dict(enabled=True, level=level))
            c.collect.grip.enabled = True
            envs.append(BinEnv(c, 2, history=4, device="cpu", seed=0))
        for e in envs:
            e.reset()
        g = torch.Generator().manual_seed(0)
        for _ in range(5):
            a = torch.rand(2, 28, generator=g) * 2 - 1
            (o1, r1, d1, i1), (o2, r2, d2, i2) = (e.step(a) for e in envs)
            assert torch.equal(o1["o"], o2["o"]) and torch.equal(r1, r2) and torch.equal(d1, d2)
            assert set(i1) - set(i2) == {"m/pose_odd_frac", "m/nonpalmar_frac"}
            assert all(torch.equal(i1[k], i2[k]) for k in i2)
        for e in envs:
            e.sim.pool.shutdown()


def test_presets():
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        a, b, v29 = (OmegaConf.to_container(compose("config", [f"+experiment={p}"]), resolve=True) for p in (
            "blind_free_grip_ycb", "blind_free_grip_ycb_scratch", "blind_pinch_lift_ycb_scratch_large"))
    assert "v29_blind_pinch_lift_ycb_scratch_large/ckpt/last.pt" in a["init_from"] and b["init_from"] is None
    assert (a["policy"]["reset_log_std"], b["policy"]["reset_log_std"]) == (-1.0, None)
    assert b["policy"]["init_log_std"] == b["policy"]["max_log_std"] == a["policy"]["max_log_std"] == -1.0
    pa, pb = (x["env"]["start"]["pregrasp"] for x in (a, b))
    assert (pa.pop("p_start"), pb.pop("p_start")) == (0.15, 0.7)
    assert pa["p_end"] == 0.05 and pa["anneal"] == 0.6 and pa["loose"]["enabled"] and pa["loose"]["share"] == 0.3
    c = a["env"]["collect"]
    assert c["grip"]["gamma"] == a["ppo"]["gamma"] and c["clamp"]["level"] == "stable" and c["posture"]["w"] == -0.2
    assert a["train"]["stages"]["collector"]["iters"] == 3816 and a["ckpt_every"] == 96
    assert a["env"]["obs_groups"] == v29["env"]["obs_groups"]
    oa, o29 = (x["env"]["objects"] for x in (a, v29))
    assert oa["focus"]["enabled"] and not o29["focus"]["enabled"]
    assert {k: v for k, v in oa.items() if k != "focus"} == {k: v for k, v in o29.items() if k != "focus"}
    assert all(a[k] == v29[k] for k in ("dim", "depth", "policy_hidden") if k in v29)
    for x in (a, b):
        for k in ("name", "version", "description", "init_from"):
            x.pop(k)
        x["policy"].pop("reset_log_std")
    assert a == b


def test_preset_trains_and_opens_the_hand(tmp_path):
    """v36b end to end on two CPU worlds: pregrasp bank with loose states, rollouts, updates, the freedom schedule."""
    from test_train import make_cfg

    from tacfind.train.logger import RunLogger
    from tacfind.train.trainer import Trainer
    cfg = make_cfg(tmp_path, "+experiment=blind_free_grip_ycb_scratch", "max_iters=null", "heldout_probe.every=0",
                   "train.stages.collector.iters=2", "env.hand.free.anneal=1.0", "env.start.pregrasp.steps=60")
    logger = RunLogger(cfg)
    tr = Trainer(cfg, logger)
    tr.run()
    assert tr.env.soft_hand and tr.env.free_share == pytest.approx(0.1 + 0.9 * 0.5)  # the second of two iterations
    rec = logger.records[-1]
    assert {"rollout/pose_odd_frac", "rollout/nonpalmar_frac", "reward/posture", "reward/grip"} <= set(rec)
    assert np.isfinite(rec["loss/policy"])
    tr.close()
