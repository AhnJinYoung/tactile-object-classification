"""`objects.focus` (envs/focus.py) and `start.pregrasp.types` (envs/pregrasp.py): off = unchanged draws, weights
followed within the world's own set, few-object scenes, uniform draws outside training."""

import hashlib
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.explorer import Explorer
from tacfind.envs.focus import Focus, weighted_pick
from tacfind.envs.pregrasp import PregraspBank


def close(env):
    env.sim.pool.shutdown()


def test_weighted_pick_follows_the_weights_inside_the_block():
    w = torch.tensor([1.0, 1, 4, 2, 2, 9, 1])  # blocks: 0-2, 3-4, 5-5, (empty), 6-6
    start, count = torch.tensor([0, 3, 5, 6, 6]), torch.tensor([3, 2, 1, 0, 1])
    block = torch.arange(5).repeat(20000)
    u = torch.rand(len(block), generator=torch.Generator().manual_seed(0))
    u[:5], u[5:10] = 0.0, 1 - 2**-24  # the ends of the range stay in the block
    idx = weighted_pick(u, w.double().cumsum(0), start[block], count[block])
    used = count[block] > 0
    assert ((idx >= start[block]) & (idx < start[block] + count[block]))[used].all() and (idx < len(w)).all()
    share = torch.bincount(idx[block == 0], minlength=3)[:3] / 20000
    assert torch.allclose(share, torch.tensor([1 / 6, 1 / 6, 4 / 6]), atol=0.015)


def fake_focus(n=6, **kw):
    env = SimpleNamespace(clouds=torch.zeros(n, 1, 6), device="cpu")
    f = Focus(env, SimpleNamespace(**(dict(max=4.0, decay=0.9, min_episodes=100) | kw)))
    f.weigh = lambda: None
    return f


def test_weights_clipped_and_one_with_too_few_episodes():
    f = fake_focus()
    f.new_episodes[:] = torch.tensor([1000.0, 1000, 1000, 1000, 1000, 50])
    f.new_lifts[:] = torch.tensor([800.0, 600, 300, 100, 0, 0])
    f.update()  # median rate 0.3
    assert torch.allclose(f.w, torch.tensor([1.0, 1.0, 1.0, 3.0, 4.0, 1.0]), atol=1e-4)
    assert (f.new_episodes == 0).all() and f.episodes[0] == 1000
    f.update()  # nothing new: the sums decay, the rates stay
    assert f.episodes[0] == 900 and torch.allclose(f.w[3], torch.tensor(3.0), atol=1e-4)
    f = fake_focus()
    f.update()
    assert (f.w == 1).all()  # no data at all


def focus_cfg(cfg, **kw):
    cfg.task, cfg.bank_size, cfg.objects.n_sets, cfg.objects.split = "collect", 32, 4, "v2"
    cfg.objects.focus.enabled = True
    cfg.objects.focus.update(kw)
    return cfg


def test_env_draws_hard_scenes_of_its_own_set(cfg):
    env = BinEnv(focus_cfg(cfg, few=1.0), 16, history=10, device="cpu", seed=0, focus=True)
    n = env.bank_valid.sum(1)
    assert ((n >= 1) & (n <= 2)).all()  # few = 1: only scenes with one or two objects
    f, hard = env.focus, int(env.lib_ids[env.object_sets[0, 0]])
    sets = torch.repeat_interleave(torch.arange(len(env.bank_count)), env.bank_count)
    want = env.lib_ids[torch.as_tensor(env.object_sets)[sets].gather(1, env.bank_active)]
    assert torch.equal(f.scene_lib, want)
    f.w[hard] = 100.0
    f.weigh()
    p, seen, own = torch.diff(f.scene_cum, prepend=torch.zeros(1)), 0, 0
    in_set0 = sets == 0
    has = (f.scene_lib == hard) & env.bank_valid
    expect = float(p[in_set0 & has.any(1)].sum() / p[in_set0].sum())
    for _ in range(40):
        env.reset()
        scene = env.lib_of(env.active)
        ok = torch.as_tensor(env.object_sets)[env.world_set]  # every object on the table is one of the world's set
        assert ((env.lib_ids[ok][:, None] == scene[..., None]).any(2) | ~env.slot_valid).all()
        w0 = env.world_set == 0
        seen, own = seen + int(((scene == hard) & env.slot_valid).any(1)[w0].sum()), own + int(w0.sum())
    assert abs(seen / own - expect) < 0.15
    close(env)


def test_few_share_of_the_drops(cfg):
    env = BinEnv(focus_cfg(cfg, few=0.3), 16, history=10, device="cpu", seed=0, focus=True)
    n = torch.cat([env._n_objects() for _ in range(400)])
    assert abs(float((n <= 2).float().mean()) - 0.3) < 0.03 and set(n.tolist()) == set(range(1, 9))
    env.focus = None
    assert int(torch.cat([env._n_objects() for _ in range(50)]).min()) == 3
    close(env)


def test_counts_reach_the_focus(cfg):
    env = BinEnv(focus_cfg(cfg), 4, history=10, device="cpu", seed=0, focus=True)
    lib = env.lib_of(env.active)
    done = torch.tensor([True, False, True, False])
    env.task.count(done, lib, torch.where(done, lib[:, 0], -1))
    assert torch.equal(env.focus.new_episodes, env.task.obj_episodes.float()) and env.focus.new_lifts.sum() == 2
    env.task.take_counts()  # the logger clears its own sums only
    assert env.focus.new_episodes.sum() > 0
    m = env.focus.metrics(True)
    assert len(m) == 2 + len(env.split_objects) and m["focus/w_max"] == 1
    close(env)


def test_focus_only_in_training_worlds(cfg):
    """Without `focus=True` (evaluation, probe) an enabled focus changes nothing: same bank, same resets."""
    states = []
    for on in (False, True):
        focus_cfg(cfg).objects.focus.enabled = on
        env = BinEnv(cfg, 4, history=10, device="cpu", seed=3)
        assert env.focus is None
        env.reset(), env.reset()
        states.append((env.bank_pose, env.sim.qpos.clone(), env.gen.get_state()))
        close(env)
    assert all(torch.equal(a, b) for a, b in zip(*states))


def bank_env(cfg, types=None, n=8, **kw):
    cfg.task, cfg.start.random, cfg.start.hand_posture, cfg.hand.coupling = "collect", True, "pinch", "claw"
    cfg.objects.split, cfg.n_active = "v2", [1, 2]
    cfg.start.pregrasp.update(dict(enabled=True, steps=300, capture="touch", p_start=1.0, types=types))
    return BinEnv(cfg, n, history=10, device="cpu", seed=0, **kw)


def grasps(cfg):
    ex = cfg.explorer
    pinch = dict(share=1, close=list(ex.close), pre=ex.grasp_pre, shift=list(ex.grasp_shift), tilt=ex.grasp_tilt,
                 need=["thumb_pad", "finger_pad"])
    curled = [1.5, 0, 1.7, 1.3]
    tripod = pinch | dict(close=[*ex.close[:13], *curled, 0, *curled], need=["thumb", "fingers"],
                          pre=[*[0.3 * v for v in ex.close[:13]], *curled, 0, *curled])
    return {"pinch": pinch, "tripod": tripod}


def test_one_pinch_type_explores_as_before(cfg):
    """The explorer given today's pinch as an explicit type acts exactly as without types."""
    acts = []
    for types in (None, True):
        env = bank_env(cfg)
        ex = Explorer(env, seed=1, grasps=None if types is None else {
            "pinch": SimpleNamespace(**OmegaConf.to_container(OmegaConf.create(grasps(cfg)["pinch"])))})
        obs, h = env.reset(), hashlib.sha256()
        for _ in range(60):
            a = ex.act(obs)
            h.update(a.numpy().tobytes())
            obs, *_ = env.step(a)
        acts.append(h.hexdigest())
        close(env)
    assert acts[0] == acts[1]


def test_types_bank_and_weighted_starts(cfg):
    cfg.objects.focus.enabled = True
    env = bank_env(cfg, grasps(cfg), focus=True)
    stats = PregraspBank(env, cfg.start.pregrasp).build()
    bank, st = env.pregrasp, env.pregrasp.state
    assert env.cfg.hand.coupling == "claw" and stats["kept"] > 0  # uncoupled only while building
    table = torch.tensor([list(t.values()) for t in stats["per_object_type"].values()])
    assert int(table.sum()) == stats["kept"] == len(st["kind"]) and table[..., 1].sum() == 0
    assert (env.focus.new_episodes == 0).all() and len(bank.cum) == len(st["set"])
    env.focus.w[st["aim_lib"][0]] = 4.0
    env.focus.weigh()
    assert torch.allclose(torch.diff(bank.cum, prepend=torch.zeros(1)), env.focus.w[st["aim_lib"]].double())
    env.reset()
    hand = env.sim.qpos[:, env.qadr[6:]]
    d = (hand[:, None] - st["hand"][None]).abs().amax(-1) + 9.0 * (st["set"][None] != env.world_set[:, None])
    used = env.from_pregrasp
    assert used.any() and (d.amin(1)[used] < 0.1).all()  # a state of the world's own set, joint noise 0.02 rad
    close(env)


def test_unknown_part_is_refused(cfg):
    env = bank_env(cfg, {"x": grasps(cfg)["pinch"] | {"need": ["elbow"]}}, n=1)
    with pytest.raises(AssertionError):
        PregraspBank(env, cfg.start.pregrasp)
    close(env)
