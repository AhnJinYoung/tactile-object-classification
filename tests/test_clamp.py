"""Tight grasp (tacfind/envs/clamp.py and its use in collect.py): pad clamp, lift quality, clamp budget, shake, hold
timer, the bar metrics, and init_from + reset_log_std."""

from types import SimpleNamespace

import torch
from test_collect import fake_env, make
from test_grab import StubGrab

from tacfind.envs.clamp import Shake, pad_clamp
from tacfind.train.logger import rates

X, Y = [1.0, 0, 0], [0, 1.0, 0]


def reading(pads: dict[int, tuple[int, list[float]]], n: int = 2, k: int = 3) -> dict:
    """World 0's pads {pad: (slot, outward object normal)}; world 1 touches nothing."""
    touch, normal = torch.zeros(n, 5, k), torch.zeros(n, 5, 3)
    for pad, (slot, nrm) in pads.items():
        touch[0, pad, slot], normal[0, pad] = 1.0, torch.tensor(nrm)
    return {"slot_force": touch, "valid": touch.sum(-1) > 0, "normal_base": normal}


def clamped(pads, thumb=True):
    r = reading(pads)
    return pad_clamp(r["slot_force"] > 0, r["normal_base"], 120.0, thumb)[0].tolist()


def test_clamp_needs_opposing_pads_with_the_thumb_on_one_object():
    neg = [-1.0, 0, 0]
    assert clamped({0: (1, X), 1: (1, neg)}) == [False, True, False]  # thumb vs index from opposite sides
    assert not any(clamped({1: (1, X), 2: (1, neg)}))  # index and middle: no thumb (adjacent pads, a wedge)
    assert clamped({1: (1, X), 2: (1, neg)}, thumb=False)[1]  # ... which only counts without `thumb`
    assert not any(clamped({0: (1, X), 1: (2, neg)}))  # thumb and index on different objects
    assert not any(clamped({0: (1, X), 1: (1, Y)}))  # 90 deg apart: resting on two pads, not squeezed


def clamp_env(**clamp):
    env = fake_env()
    c = env.cfg.collect
    for k, v in dict(w_lift=5.0, lift_mode="carried", lift_shape="sqrt", carried_steps=1, carried_clearance=0.003,
                     w_grab=0.0, w_sense=0.0, lift_height=0.1, hold_time=0.1).items():
        setattr(c, k, v)
    c.clamp = SimpleNamespace(**(dict(enabled=True, angle=120.0, thumb=True, q_low=0.15, w_step=0.3, budget=0.1,
                                      success=True) | clamp))
    task = make(env)
    task.grab = StubGrab(torch.tensor([[True, False, False], [False, False, False]]))  # world 0 carries slot 0
    return env, task


def step(task, r, h):
    info = {"height": torch.tensor([[h, 0.0, 0.0], [h, 0.0, 0.0]]), "timeout": torch.zeros(2, dtype=torch.bool)}
    return task(r, info, torch.zeros(2, 28), torch.zeros(2, 28))[2]


def test_lift_quality_and_clamp_budget():
    _, task = clamp_env()
    clamp, wedge = reading({0: (0, X), 1: (0, [-1.0, 0, 0])}), reading({1: (0, X), 2: (0, [-1.0, 0, 0])})
    assert abs(step(task, clamp, 0.1)["r/lift"][0] - 5.0) < 1e-5  # q_full
    assert abs(step(task, wedge, 0.1)["r/lift"][0] - 0.75) < 1e-5  # q_low = 0.15
    _, task = clamp_env()
    task.grab = StubGrab(torch.zeros(2, 3, dtype=torch.bool))  # nothing carried: the clamp is on the table
    paid = [round(step(task, clamp, 0.0)["r/clamp"][0].item(), 4) for _ in range(4)]
    assert paid == [0.3, 0.3, 0.0, 0.0]  # budget 0.1 s = 2 steps per episode
    task.reset(torch.tensor([True, False]))
    assert step(task, clamp, 0.0)["r/clamp"][0] == 0.3


def test_hold_needs_the_clamp_and_restarts_after_a_drop():
    _, task = clamp_env()  # hold_time 0.1 s = 2 steps
    clamp, wedge = reading({0: (0, X), 1: (0, [-1.0, 0, 0])}), reading({1: (0, X), 2: (0, [-1.0, 0, 0])})
    out = step(task, wedge, 0.12)
    assert out["hold_s"][0] == 0 and not out["success"][0]  # carried high but not clamped: no hold
    out = step(task, clamp, 0.12)
    assert out["c/hold_start"][0] == 1 and abs(out["hold_s"][0] - 0.05) < 1e-6
    task.grab.carried[0, 0] = False  # dropped
    out = step(task, clamp, 0.12)
    assert out["hold_s"][0] == 0 and out["c/hold_drop"][0] == 1 and not out["success"][0]
    task.grab.carried[0, 0] = True
    outs = [step(task, clamp, 0.12) for _ in range(2)]
    assert outs[-1]["success"][0] and outs[-1]["c/hold_done"][0] == 1


def test_shake_only_on_carried_objects_above_5cm():
    n, k, body = 3, 2, torch.tensor([[1, 2], [1, 2], [1, 2]])
    mass = torch.tensor([0.0, 0.2, 0.5]).expand(n, 3).clone()
    env = SimpleNamespace(n=n, k=k, device=torch.device("cpu"), t=torch.tensor([4, 4, 5]),
                          cfg=SimpleNamespace(timestep=0.002, substeps=25), obj_body=torch.arange(3),
                          active=body, randomizer=SimpleNamespace(mass=mass), gravity=torch.tensor([0, 0, -9.81]),
                          gen=torch.Generator().manual_seed(0), xfrc_shake=torch.zeros(n, 3, 6))
    shake = Shake(env, SimpleNamespace(scale=[0.5, 1.5], period=0.2, min_height=0.05))
    carried = torch.tensor([[True, False], [True, True], [True, False]])
    height = torch.tensor([[0.08, 0.08], [0.03, 0.06], [0.08, 0.0]])
    mag = shake(carried, height)
    f = shake.force.norm(dim=-1)
    assert 0.5 * 0.2 * 9.81 <= f[0, 0] <= 1.5 * 0.2 * 9.81 and f[0, 1] == 0  # carried high / not carried
    assert f[1, 0] == 0 and 0.5 * 0.5 * 9.81 <= f[1, 1] <= 1.5 * 0.5 * 9.81  # below 5 cm / above
    assert f[2].sum() == 0  # step 5: between pulses (every 4 steps)
    assert torch.allclose(env.xfrc_shake[0, 1, :3], shake.force[0, 0]) and torch.allclose(mag, f.amax(1))


def test_bar_metrics():
    _, task = clamp_env()
    task.env.t = torch.tensor([60, 140])  # 3 s and 7 s into the episode
    out = step(task, reading({0: (0, X), 1: (0, [-1.0, 0, 0])}), 0.02)
    assert out["c/first_touch"].tolist() == [1, 0] and abs(out["c/first_touch_s"][0] - 3.0) < 1e-6
    assert step(task, reading({0: (0, X)}), 0.02)["c/first_touch"][0] == 0  # only the first touch counts
    s = {"episodes": torch.tensor(4.0), "steps": torch.tensor(10.0), "ret": torch.tensor(0.0),
         "success": torch.tensor(1.0), "wrong": torch.tensor(0.0), "len": torch.tensor(1.0),
         "contact": torch.tensor(0.0), "touch_target": torch.tensor(0.0), "grab": torch.tensor(0.0),
         "c/first_touch": torch.tensor(2.0), "c/first_touch_s": torch.tensor(7.0), "c/first_touch_5s": torch.tensor(1.0),
         "c/lift_steps": torch.tensor(10.0), "c/lift_clamped": torch.tensor(4.0), "c/hold_start": torch.tensor(4.0),
         "c/hold_done": torch.tensor(1.0), "c/hold_drop": torch.tensor(3.0),
         "c/hold_lost": torch.tensor(1.0)}
    out = rates(s)
    assert (out["rollout/time_to_first_touch"], out["rollout/first_touch_within_5s"], out["rollout/clamp_frac"],
            out["rollout/hold_survived"], out["rollout/drop_rate"], out["rollout/object_lost_rate"]) == (
                3.5, 0.25, 0.4, 0.25, 0.75, 0.25)


def test_init_from_with_reset_log_std(tmp_path):
    """A tiny v6-format checkpoint (a blind collector model) loads whole, and the action noise restarts at -1."""
    from test_train import make_cfg

    from tacfind.train.logger import RunLogger
    from tacfind.train.trainer import Trainer
    cfg = make_cfg(tmp_path, "+experiment=collector", "policy.init_log_std=-1.0")
    source = Trainer(cfg, None)
    with torch.no_grad():
        for p in source.model.parameters():
            p.add_(0.01)
        source.model.policy.log_std.fill_(-0.45)  # v6 ended near std 0.64
    torch.save({"model": source.model.state_dict()}, tmp_path / "v6.pt")
    source.env.sim.pool.shutdown()
    cfg = make_cfg(tmp_path, "+experiment=collector", "policy.init_log_std=0.0", f"init_from={tmp_path / 'v6.pt'}",
                   "+policy.reset_log_std=-1.0")
    tr = Trainer(cfg, RunLogger(cfg))
    want = source.model.state_dict()
    for name, value in tr.model.state_dict().items():
        expect = torch.full_like(value, -1.0) if name == "policy.log_std" else want[name]
        assert torch.equal(value, expect), name
    tr.env.sim.pool.shutdown()
