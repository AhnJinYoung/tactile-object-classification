"""Failure taxonomy (tacfind/report/failures.py, failure_block.py) on hand-made records (numpy only)."""

import numpy as np

from tacfind.report.failure_block import funnel
from tacfind.report.failure_stats import stage_of
from tacfind.report.failures import carry_of, classify, derived, shape_rank


def episodes() -> dict:
    """Six target-present episodes in scenes [target lib 7 in slot 1, lib 3 in slot 0]: success, wrong pick, wedge,
    never touched, touched only, lifted and let go."""
    n, k = 6, 3
    scene = np.tile([3, 7, -1], (n, 1))
    lift = np.zeros((n, k))
    lift[[0, 5], 1] = 1
    pos0 = np.zeros((n, k, 3))
    pos0[:, 0, :2], pos0[:, 1, :2] = [0.3, 0.0], [0.0, 0.0]
    return {"outcome": np.array([0, 1, 3, 2, 2, 2]), "target": np.full(n, 7), "scene": scene,
            "target_touched": np.array([True, False, True, False, True, True]), "touched": np.array([1, 1, 1, 0, 1, 1]),
            "n_lift": lift, "pos0": pos0, "radius": np.tile([0.05, 0.04, 0.0], (n, 1)), "tcp0": np.zeros((n, 3)),
            "dmin": np.full((n, k), 0.1), "t_touch": np.full((n, k), 1.0), "on_s": np.ones((n, k)),
            "conf_on_max": np.full((n, k), 0.5), "world": np.arange(n), "ep": np.zeros(n, int),
            "shape": np.tile([0.4, 1.0, np.nan], (n, 1)), "picked_slot": np.array([1, 0, -1, -1, -1, -1])}


def test_every_episode_gets_one_class():
    ep = episodes()
    assert classify(ep, True).tolist() == ["ok", "D", "E", "A", "B", "C"]
    absent = {"outcome": np.array([1, 2, 3])}
    assert classify(absent, False).tolist() == ["F", "ok", "E"]


def test_derived_layout_of_the_target():
    d = derived(episodes())
    assert d["slot"].tolist() == [1] * 6 and np.allclose(d["radius"], 0.04)
    assert np.allclose(d["gap"], 0.3 - 0.05 - 0.04) and np.allclose(d["approach"], 0.06)


def test_funnel_drops_sum_to_the_stage_losses():
    ep = episodes()
    a = {"ep": ep, "d": derived(ep), "cls": classify(ep, True)}
    assert stage_of(a).tolist() == [3, 0, 1, 0, 1, 2]
    f = funnel(a, "train")
    assert [s["k"] for s in f["stages"]] == [6, 4, 2, 1]
    assert {d["cls"]: d["k"] for d in f["drops"][1]} == {"A": 1, "D": 1}
    assert {d["cls"]: d["k"] for d in f["drops"][2]} == {"B": 1, "E": 1} and f["drops"][3][0]["cls"] == "C"


def test_shape_rank_leaves_the_target_out_and_carries_match_episodes():
    ep = episodes()
    r, cand = shape_rank(ep, derived(ep))
    assert r[1] == 1 and cand[1] == 1
    assert carry_of(ep, {"world": np.array([5, 0]), "ep": np.array([0, 0])}).tolist() == [5, 0]
