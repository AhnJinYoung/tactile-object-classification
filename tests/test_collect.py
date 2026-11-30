"""Collect task (tacfind/envs/collect.py): reward terms, held / success detection, per-object counts, and the env."""

from types import SimpleNamespace

import pytest
import torch

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.collect import CollectTask

N, K = 2, 3


def fake_env():
    c = SimpleNamespace(w_sense=0.05, w_grab=1.0, w_lift=0.5, grab_time=0.1, lift_height=0.1, hold_time=0.1,
                        held_clearance=0.01)
    cfg = SimpleNamespace(collect=c, timestep=0.002, substeps=25, reward=SimpleNamespace(action_rate=-0.1))
    return SimpleNamespace(cfg=cfg, n=N, k=K, device=torch.device("cpu"), clouds=torch.zeros(5, 1, 6),
                           slot_valid=torch.tensor([[True, True, False], [True, False, False]]),
                           active=torch.tensor([[3, 1, 0], [2, 4, 0]]), lib_of=lambda bodies: bodies)


def reading(pads_on: dict[tuple[int, int], list[int]]) -> dict:
    """Tactile reading where world i's pads `pads` push on slot k: {(i, k): pads}."""
    slot_force = torch.zeros(N, 5, K)
    for (i, k), pads in pads_on.items():
        slot_force[i, pads, k] = 1.0
    return {"slot_force": slot_force, "valid": slot_force.sum(-1) > 0}


def test_terms_held_and_success():
    task = CollectTask(fake_env())  # grab_time 0.1 s = 2 steps, hold_time 2 steps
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
    task = CollectTask(fake_env())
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
    task = CollectTask(fake_env())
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
    task = CollectTask(options(sense_budget=0.1))
    a, info = torch.zeros(N, 28), {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}
    r = reading({(0, 0): [1], (1, 0): [1]})
    paid = [round(task(r, info, a, a)[2]["r/sense"][0].item(), 6) for _ in range(4)]
    assert paid == [0.05, 0.05, 0.0, 0.0]  # 2 steps, then nothing until the episode restarts
    task.reset(torch.tensor([True, False]))
    assert torch.allclose(task(r, info, a, a)[2]["r/sense"], torch.tensor([0.05, 0.0]))


def test_ladder_pays_the_higher_rung_within_its_budget():
    task = CollectTask(options(w_multi=0.1, w_oppose=0.3, ladder_budget=0.1, grab_time=10.0))
    a, info = torch.zeros(N, 28), {"height": torch.zeros(N, K), "timeout": torch.zeros(N, dtype=torch.bool)}
    r = reading({(0, 0): [0, 1], (1, 0): [1, 2]})  # world 0: thumb + index (oppose); world 1: index + middle (multi)
    out = [task(r, info, a, a)[2] for _ in range(3)]
    assert torch.allclose(torch.stack([o["r/oppose"] for o in out]), torch.tensor([[0.3, 0.0], [0.3, 0.0], [0, 0]]))
    assert torch.allclose(torch.stack([o["r/multi"] for o in out]), torch.tensor([[0.0, 0.1], [0.0, 0.1], [0, 0]]))


def test_success_bonus_once_and_defaults_unchanged():
    plain_task, bonus = CollectTask(fake_env()), CollectTask(options(w_success=20.0))
    a = torch.zeros(N, 28)
    info = {"height": torch.tensor([[0.0, 0.12, 0.0], [0.0, 0.0, 0.0]]), "timeout": torch.zeros(N, dtype=torch.bool)}
    r = reading({(0, 1): [0, 1]})
    for _ in range(4):
        r0, d0, o0 = plain_task(r, info, a, a)
        r1, d1, o1 = bonus(r, info, a, a)
    assert d0.tolist() == d1.tolist() == [True, False] and "r/success" not in o0  # the default logs no new term
    assert torch.allclose(r1 - r0, torch.tensor([20.0, 0.0])) and o1["r/success"].tolist() == [20.0, 0.0]
