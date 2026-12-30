"""Collect task (tacfind/envs/collect.py): reward terms, held / success detection, per-object counts, and the env."""

from types import SimpleNamespace

import pytest
import torch

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.collect import CollectTask
from tacfind.envs.explorer import Explorer
from tacfind.envs.novelty import Novelty

N, K = 2, 3


class StubNovelty:
    """Novelty without a simulator (the fake env has none): nothing new, ever."""

    def __init__(self, env):
        self.n = env.n

    def reset(self, mask):
        pass

    def __call__(self, r):
        z = torch.zeros(self.n)
        return {"new_points": z, "new_objects": z, "new_cells": z, "coverage": z, "objects": z}


def make(env):
    """CollectTask on the fake env, with the novelty tracker stubbed."""
    import tacfind.envs.collect as module
    real, module.Novelty = module.Novelty, StubNovelty
    try:
        return CollectTask(env)
    finally:
        module.Novelty = real


def fake_env():
    c = SimpleNamespace(w_sense=0.05, w_grab=1.0, w_lift=0.5, grab_time=0.1, lift_height=0.1, hold_time=0.1,
                        held_clearance=0.01)
    cfg = SimpleNamespace(collect=c, timestep=0.002, substeps=25, reward=SimpleNamespace(action_rate=-0.1))
    return SimpleNamespace(cfg=cfg, n=N, k=K, device=torch.device("cpu"), clouds=torch.zeros(5, 1, 6),
                           slot_valid=torch.tensor([[True, True, False], [True, False, False]]),
                           active=torch.tensor([[3, 1, 0], [2, 4, 0]]), lib_of=lambda bodies: bodies,
                           t=torch.zeros(N, dtype=torch.long))


def reading(pads_on: dict[tuple[int, int], list[int]]) -> dict:
    """Tactile reading where world i's pads `pads` push on slot k: {(i, k): pads}."""
    slot_force = torch.zeros(N, 5, K)
    for (i, k), pads in pads_on.items():
        slot_force[i, pads, k] = 1.0
    return {"slot_force": slot_force, "valid": slot_force.sum(-1) > 0}


def test_terms_held_and_success():
    task = make(fake_env())  # grab_time 0.1 s = 2 steps, hold_time 2 steps
    a = torch.zeros(N, 28)
    height = torch.tensor([[0.0, 0.02, 0.0], [0.0, 0.0, 0.0]])  # world 0 slot 1 is 2 cm off the table
    info = {"height": height, "timeout": torch.zeros(N, dtype=torch.bool)}
    # world 0: thumb + index on slot 1 (a pinch); world 1: index only on slot 0 (a touch)
    r = reading({(0, 1): [0, 1], (1, 0): [1]})
    reward, done, out = task(r, info, a, a)
    assert out["sense"].tolist() == [True, True] and out["grab"].tolist() == [False, False]  # 1 of 2 pinch steps
    assert torch.allclose(reward, torch.tensor([0.05, 0.05]))
    reward, done, out = task(r, info, a, a)
    assert out["grab"].tolist() == [True, False] and torch.allclose(out["r/grab"], torch.tensor([1.0, 0.0]))
    assert torch.allclose(out["r/lift"], torch.tensor([0.1, 0.0]))
    info["height"] = torch.tensor([[0.0, 0.05, 0.3], [0.2, 0.0, 0.0]])  # world 0 slot 2 empty, world 1 not held
    reward, done, out = task(r, info, a, torch.ones(N, 28))
    assert torch.allclose(out["r/lift"], torch.tensor([0.25, 0.0])) and torch.allclose(out["r/action_rate"],
                                                                                         torch.full((N,), -0.1))
    assert torch.allclose(reward, sum(out[k] for k in out if k.startswith("r/"))) and not done.any()
    info["height"][0, 1] = 0.12
    task(r, info, a, a)
    reward, done, out = task(r, info, a, a)  # lifted and held for 2 steps: success, the world ends
    assert done.tolist() == [True, False] and out["success"].tolist() == [True, False]
    assert out["lifted"].tolist() == [1, -1] and torch.allclose(out["r/lift"][0], torch.tensor(0.5))
    episodes, success = task.take_counts()
    assert episodes.tolist() == [0, 1, 0, 1, 0] and success.tolist() == [0, 1, 0, 0, 0]
    assert task.take_counts()[0].sum() == 0  # cleared


def test_a_break_in_the_pinch_restarts_the_count():
    task = make(fake_env())
    a, info = torch.zeros(N, 28), {"height": torch.full((N, K), 0.05), "timeout": torch.zeros(N, dtype=torch.bool)}
    pinch, thumb_only = reading({(0, 0): [0, 2]}), reading({(0, 0): [0]})
    for r, held in [(pinch, False), (thumb_only, False), (pinch, False), (pinch, True)]:
        assert task(r, info, a, a)[2]["grab"][0].item() == held
    task.reset(torch.tensor([True, False]))
    assert task(pinch, info, a, a)[2]["grab"][0].item() is False


@pytest.mark.parametrize("steps", [12])
def test_env_collect_task(cfg, steps):
    cfg.task = "collect"
    env = BinEnv(cfg, 3, history=10, device="cpu", seed=0)
    env.reset()
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        obs, reward, done, info = env.step(torch.rand(3, 28, generator=g) * 2 - 1)
        terms = sum(info[k] for k in info if k.startswith("r/"))
        assert torch.allclose(reward, terms) and torch.equal(info["trunc"], done) and not info["wrong_pick"].any()
        assert torch.equal(info["sense"], (info["tip_obj"] >= 0).any(1))  # pad-object contacts only
        assert info["height"].shape == (3, env.k) and (info["height"][~env.slot_valid] == 0).all()
    env.sim.pool.shutdown()


def test_a_pinch_on_a_resting_object_is_not_held():
    task = make(fake_env())
    a, info = torch.zeros(N, 28), {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}
    for _ in range(4):
        reward, _, out = task(reading({(0, 0): [0, 1]}), info, a, a)
    assert not out["grab"].any() and torch.allclose(reward, torch.tensor([0.05, 0.0]))  # sense only


def options(**kw):
    """The fake env with reward options set (dt = 0.05 s: a 0.1 s budget is 2 steps)."""
    env = fake_env()
    for k, v in kw.items():
        setattr(env.cfg.collect, k, v)
    return env


def test_sense_budget_stops_paying():
    task = make(options(sense_budget=0.1))
    a, info = torch.zeros(N, 28), {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}
    r = reading({(0, 0): [1], (1, 0): [1]})
    paid = [round(task(r, info, a, a)[2]["r/sense"][0].item(), 6) for _ in range(4)]
    assert paid == [0.05, 0.05, 0.0, 0.0]  # 2 steps, then nothing until the episode restarts
    task.reset(torch.tensor([True, False]))
    assert torch.allclose(task(r, info, a, a)[2]["r/sense"], torch.tensor([0.05, 0.0]))


def test_ladder_pays_the_higher_rung_within_its_budget():
    task = make(options(w_multi=0.1, w_oppose=0.3, ladder_budget=0.1, grab_time=10.0))
    a, info = torch.zeros(N, 28), {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}
    r = reading({(0, 0): [0, 1], (1, 0): [1, 2]})  # world 0: thumb + index (oppose); world 1: index + middle (multi)
    out = [task(r, info, a, a)[2] for _ in range(3)]
    assert torch.allclose(torch.stack([o["r/oppose"] for o in out]), torch.tensor([[0.3, 0.0], [0.3, 0.0], [0, 0]]))
    assert torch.allclose(torch.stack([o["r/multi"] for o in out]), torch.tensor([[0.0, 0.1], [0.0, 0.1], [0, 0]]))


def test_success_bonus_once_and_defaults_unchanged():
    plain_task, bonus = make(fake_env()), make(options(w_success=20.0))
    a = torch.zeros(N, 28)
    info = {"height": torch.tensor([[0.0, 0.12, 0.0], [0.0, 0.0, 0.0]]), "timeout": torch.zeros(N, dtype=torch.bool)}
    r = reading({(0, 1): [0, 1]})
    for _ in range(4):
        r0, d0, o0 = plain_task(r, info, a, a)
        r1, d1, o1 = bonus(r, info, a, a)
    assert d0.tolist() == d1.tolist() == [True, False] and "r/success" not in o0  # the default logs no new term
    assert torch.allclose(r1 - r0, torch.tensor([20.0, 0.0])) and o1["r/success"].tolist() == [20.0, 0.0]


def test_pressing_on_the_table_alone_costs_a_share_of_the_overforce():
    """20 N on the index pad, limit 18 N: the full price on an object, `overforce_table` of it on the table, the full
    price there too once the policy is skilled."""
    task = make(options(w_overforce=-0.02, pad_force_limit=18.0, link_force_limit=50.0, overforce_table=0.1))
    a, info = torch.zeros(N, 28), {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}
    r = reading({(0, 0): [1]})  # world 0: on an object; world 1: the pad feels only the table
    r["force_raw"] = torch.zeros(N, 5)
    r["force_raw"][:, 1] = 20.0
    assert torch.allclose(task(r, info, a, a)[2]["r/overforce"], torch.tensor([-0.04, -0.004]))
    task.skill = 1.0
    assert torch.allclose(task(r, info, a, a)[2]["r/overforce"], torch.tensor([-0.04, -0.04]))
    task = make(options(w_overforce=-0.02, pad_force_limit=18.0, link_force_limit=50.0, overforce_max=1.5))
    assert torch.allclose(task(r, info, a, a)[2]["r/overforce"], torch.tensor([-0.03, -0.03]))  # 2 N above, 1.5 count


def test_an_empty_hand_pays_for_being_closed():
    """Gap 4 cm of 8 cm: half the price while nothing is touched; no price while a pad feels an object or when open."""
    task, gap = make(options(w_closed=-0.1, open_gap=0.08)), torch.full((N,), 0.04)
    task._pad_gap = lambda: gap
    a, info = torch.zeros(N, 28), {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}
    out = task(reading({(1, 0): [1]}), info, a, a)[2]  # world 1 touches an object
    assert torch.allclose(out["r/closed"], torch.tensor([-0.05, 0.0])) and torch.equal(out["m/hand_gap"], gap)
    gap = torch.full((N,), 0.1)
    assert not task(reading({}), info, a, a)[2]["r/closed"].any()


def test_novel_touch_pays_each_point_once(cfg):
    """sense_mode novel on a real env: new surface points / objects are paid once per episode, coverage in [0, 1]."""
    cfg.task, cfg.collect.sense_mode, cfg.collect.w_new_cell = "collect", "novel", 0.02
    env = BinEnv(cfg, 3, history=30, device="cpu", seed=0)
    ex, obs = Explorer(env, seed=0), env.reset()
    paid_points, sense = 0.0, 0.0
    for _ in range(80):
        obs, _, done, info = env.step(ex.act(obs))
        assert not done.any()  # one episode: the counters below are not reset
        paid_points += float(info["r/new_point"].sum()) / cfg.collect.w_new_point
        sense += float(info["r/sense"].sum())
    nov = env.task.novelty
    assert sense == 0.0 and round(paid_points) == int(nov.seen.sum()) > 0  # every felt point paid exactly once
    assert nov.touched.any() and ((nov.seen.float().mean(2) >= 0) & (nov.seen.float().mean(2) <= 1)).all()
    env.reset_worlds(torch.tensor([True, False, False]))
    assert not nov.seen[0].any() and not nov.cells[0].any() and nov.seen[1:].sum() >= 0
    env.sim.pool.shutdown()


def gated_env(**target):
    """The fake env with the target gate on: world 0's target is slot 0, world 1's is slot 0 too."""
    env = fake_env()
    env.cfg.collect.target = SimpleNamespace(enabled=True, success=10.0, wrong_pick=-5.0, w_carry_distractor=-0.02,
                                             **target)
    env.target, env.target_present = torch.tensor([0, 0]), torch.tensor([True, True])
    return env


def test_target_gate_pays_grab_shaping_on_the_target_only():
    """World 0 pinches and lifts a distractor (slot 1): no grab / lift pay, the carry penalty, then a wrong pick that
    ends the episode as a terminal failure. World 1 pinches and lifts its target: grab / lift pay, then success."""
    task = make(gated_env())
    a = torch.zeros(N, 28)
    info = {"height": torch.tensor([[0.0, 0.12, 0.0], [0.12, 0.0, 0.0]]), "timeout": torch.zeros(N, dtype=torch.bool)}
    r = reading({(0, 1): [0, 1], (1, 0): [0, 1]})
    outs = [task(r, info, a, a) for _ in range(4)]  # grab_time 2 steps, then hold_time 2 steps
    (_, _, o1), (_, _, o2) = outs[0], outs[1]
    assert o1["f/touch_distractor"].tolist() == [True, False] and o1["f/touch_target"].tolist() == [False, True]
    assert o2["r/grab"].tolist() == [0.0, 1.0] and o2["r/lift"][0] == 0 and o2["r/lift"][1] > 0
    assert torch.allclose(o2["r/carry_distractor"], torch.tensor([-0.02, 0.0]))
    assert o2["f/lift_distractor"].tolist() == [True, False] and o2["f/lift_target"].tolist() == [False, True]
    reward, done, out = outs[3]
    assert done.tolist() == [True, True] and out["success"].tolist() == [False, True]
    assert out["wrong_pick"].tolist() == [True, False] and out["terminal"].tolist() == [True, False]
    assert out["r/wrong_pick"].tolist() == [-5.0, 0.0] and out["r/target_success"].tolist() == [0.0, 10.0]
    assert torch.allclose(reward, sum(out[k] for k in out if k.startswith("r/")))
    assert out["ep/target_touched"].tolist() == [0.0, 1.0] and out["ep/distractors_released"].tolist() == [0.0, 0.0]
    assert out["lifted"].tolist() == [-1, 2]  # world 1's target: slot 0 holds object 2 (lib_of = identity)


def test_target_gate_counts_released_distractors_and_timeouts():
    task = make(gated_env())
    a, timeout = torch.zeros(N, 28), torch.tensor([True, False])
    info = {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}
    task(reading({(0, 1): [1]}), info, a, a)  # world 0 touches distractor slot 1 and lets go
    info["timeout"] = timeout
    reward, done, out = task(reading({}), info, a, a)
    assert done.tolist() == [True, False] and not out["terminal"].any() and out["c/timeout_end"].tolist() == [1.0, 0.0]
    assert out["ep/distractors_released"].tolist() == [1.0, 0.0] and out["ep/chance"].tolist() == [0.5, 0.0]
    assert out["r/target_success"].sum() == 0 and out["r/wrong_pick"].sum() == 0


def test_target_gate_contact_before_lift():
    """World 0 touches its target (slot 0) on the table for 3 steps (0.15 s), then the time runs out: 0.15 s over one
    episode. World 1 never touches its target: not counted."""
    task = make(gated_env())
    a = torch.zeros(N, 28)
    info = {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}
    for _ in range(3):
        task(reading({(0, 0): [1]}), info, a, a)
    info["timeout"] = torch.tensor([True, True])
    out = task(reading({}), info, a, a)[2]
    assert torch.allclose(out["c/target_dwell_s"], torch.tensor([0.15, 0.0])) and out["c/target_dwell_n"].tolist() == [
        1.0, 0.0]


def test_target_gate_without_the_target_on_the_table():
    """Target absent in world 0 (`env.target_absent`): its slot 0 is no target, so holding it is a wrong pick and the
    grab shaping never pays; world 1 (target present) is unchanged."""
    env = gated_env()
    env.target_present = torch.tensor([False, True])
    task = make(env)
    a = torch.zeros(N, 28)
    info = {"height": torch.tensor([[0.12, 0.0, 0.0], [0.12, 0.0, 0.0]]), "timeout": torch.zeros(N, dtype=torch.bool)}
    outs = [task(reading({(0, 0): [0, 1], (1, 0): [0, 1]}), info, a, a)[2] for _ in range(4)]
    assert outs[1]["r/grab"].tolist() == [0.0, 1.0] and outs[1]["f/lift_distractor"].tolist() == [True, False]
    assert outs[3]["success"].tolist() == [False, True] and outs[3]["wrong_pick"].tolist() == [True, False]
    assert outs[3]["slot_picked"][:, 0].tolist() == [True, True] and outs[3]["slot_up"][:, 0].all()


def test_env_target_absent(cfg):
    """`target_absent`: the target given to the networks is a split object that is none of the scene's objects; no
    slot is flagged as the target; switching the option off brings the target back onto the table."""
    cfg.task, cfg.target_absent = "collect", True
    cfg.collect.target.enabled = True
    env = BinEnv(cfg, 4, history=10, device="cpu", seed=0)
    obs = env.reset()
    scene = torch.where(env.slot_valid, env.lib_of(env.active), -1)
    assert not env.target_present.any() and torch.isin(obs["target"], env.lib_ids).all()
    assert not (scene == obs["target"][:, None]).any() and not env.task.gate.is_target().any()
    obs, _, _, info = env.step(torch.zeros(4, 28))
    assert not info["success"].any() and (info["priv"].view(4, cfg.n_slots, -1)[..., -1] == 0).all()
    assert not env.world_state(0)["target_present"]
    env.target_absent = False
    env.reset_worlds(torch.tensor([True, False, False, False]))
    assert env.target_present.tolist() == [True, False, False, False]
    assert int(env.target_lib()[0]) == int(env.lib_of(env.active_target())[0])
    env.sim.pool.shutdown()


def test_an_empty_hand_pays_for_leaving_the_search_space():
    task = make(options(w_away=-0.05, away_height=0.15, away_end=0.4, w_left=-10.0))
    a, info = torch.zeros(N, 28), {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}

    def step(tcp, r=None):  # tcp (N, 3), m; the space: +-0.5 m, up to 0.15 m
        world = SimpleNamespace(sim=SimpleNamespace(site_xpos=torch.tensor(tcp)[:, None]), tcp_site=0, table_z=0.0)
        space = SimpleNamespace(env=world, lo=torch.tensor([-0.5, -0.5]), size=torch.tensor([1.0, 1.0]))
        task.novelty.away = lambda height: Novelty.away(space, height)
        _, done, out = task(r or reading({}), info, a, a)
        assert out["terminal"].equal(done) and out["r/left"].equal(-10.0 * done)  # leaving is a failure
        return out["r/away"].tolist(), done.tolist()

    inside, above, far = [0.4, 0.0, 0.1], [0.0, 0.0, 0.40], [0.0, 1.0, 0.1]  # 0, 0.25 and 0.5 m away
    assert step([inside, above]) == (pytest.approx([0.0, -0.05]), [False, False])
    assert step([above, far]) == (pytest.approx([-0.05, -0.10]), [False, True])
    assert step([far, far], reading({(0, 1): [2]})) == (pytest.approx([0.0, -0.10]), [False, True])  # touching: free


def test_an_object_that_leaves_the_table_costs_once():
    a, info = torch.zeros(N, 28), {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}
    info["dropped"] = torch.tensor([True, False])  # the env sets it only in the step the object newly leaves
    reward, _, out = make(options(w_off=-30.0))(reading({}), info, a, a)
    assert out["r/off"].tolist() == [-30.0, 0.0] and torch.equal(reward, out["r/off"])
    reward, _, out = make(fake_env())(reading({}), info, a, a)  # off: counted, not paid
    assert "r/off" not in out and not reward.any() and out["c/off_table"].tolist() == [1.0, 0.0]
