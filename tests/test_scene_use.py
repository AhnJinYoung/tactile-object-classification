"""Paired comparison of a scene-set run with its base run (tacfind/diagnostics/scene_use.py) on hand-made records
(numpy only)."""

import numpy as np

from tacfind.diagnostics.scene_use import carry_use, decision, lookalike, paired, transitions


def test_only_identical_scenes_are_paired():
    a = {"world": np.array([0, 0, 1]), "ep": np.array([0, 1, 0]), "target": np.array([5, 6, 7]),
         "scene": np.array([[5, 1], [6, 2], [7, 3]])}
    b = {"world": np.array([1, 0, 0]), "ep": np.array([0, 1, 0]), "target": np.array([7, 9, 5]),
         "scene": np.array([[7, 3], [9, 2], [5, 1]])}
    ia, ib = paired(a, b)
    assert ia.tolist() == [0, 2] and ib.tolist() == [2, 0]  # episode (0, 1) has another target in b


def test_transition_rows_are_the_base_outcomes():
    m = transitions(np.array([0, 0, 1, 2]), np.array([0, 2, 0, 2]), True)
    assert m[0].tolist() == [1, 0, 1, 0] and m[1, 0] == 1 and m[2, 2] == 1 and m.sum() == 4
    assert transitions(np.array([1, 2]), np.array([2, 2]), False).tolist() == [[0, 1, 0], [0, 1, 0], [0, 0, 0]]


def test_lookalike_ignores_the_target_and_empty_slots():
    felt = np.full((4, 4), 10.0)
    felt[0, 1] = felt[1, 0] = 2.0
    np.fill_diagonal(felt, np.inf)
    ep = {"target": np.array([0, 0, 2]), "scene": np.array([[0, 1, -1], [0, 3, -1], [2, -1, -1]])}
    assert lookalike(ep, felt).tolist() == [True, False, False]


def test_kept_picks_that_are_not_the_scene_argmax_are_counted():
    def carries(target, accepted, margin):
        n = len(target)
        rel = np.zeros((n, 4))
        rel[:, 0], rel[:, 1] = 0.5 + np.array(margin) / 2, margin
        return {"is_target": np.array(target), "accepted": np.array(accepted), "unresolved": np.zeros(n, bool),
                "rel0": rel, "rel1": rel, "rel_last": rel, "conf_max": np.full(n, 0.3)}
    rec = {"present": {"carry": carries([True, True, False, False], [True, False, True, False], [0.4, -0.1, -0.2,
                                                                                               -0.3])},
           "absent": {"carry": carries([False], [True], [0.1])}}
    u = carry_use(rec)
    assert u["kept"] == {"n": 3, "not_argmax": 1, "not_argmax_target": 0, "not_argmax_other": 1, "argmax_other": 1}
    assert u["present_kept_target"]["argmax"] == 1.0 and u["release_rate"]["other_not_argmax"] == 0.5
    assert u["auroc"]["p_last_target_vs_other"] > 0.5


def test_decision_counts_releases_and_ranks_the_confidence():
    def carries(target, accepted, conf, unresolved=None):
        n = len(target)
        return {"is_target": np.array(target), "accepted": np.array(accepted), "conf_max": np.array(conf, float),
                "conf1": np.array(conf, float), "unresolved": np.zeros(n, bool) if unresolved is None else
                np.array(unresolved)}
    ep = {"carries": np.array([2, 1]), "touched": np.array([3, 1]), "target_touched": np.array([True, False]),
          "t_end": np.array([5.0, 20.0]), "outcome": np.array([0, 2]), "target": np.array([3, 4]),
          "scene": np.array([[3, 1], [2, 4]]), "t_touch": np.array([[1.0, 0.5], [2.0, -1.0]]),
          "n_lift": np.array([[1, 1], [0, 0]]), "t_lift": np.array([[2.0, 0.8], [-1.0, -1.0]])}
    rec = {"present": {"carry": carries([True, False, False, False], [True, False, True, False], [0.9, 0.1, 0.5, 0.2],
                                        [False, False, False, True]), "ep": ep},
           "absent": {"carry": carries([False], [False], [0.05]), "ep": ep}}
    d = decision(rec)
    assert d["n_other"] == 3 and d["n_target"] == 1  # the unresolved carry is left out
    assert abs(d["release_other"] - 2 / 3) < 1e-9 and d["release_target"] == 0.0
    assert d["auroc_keep_other"] == 1.0 and d["auroc_target_vs_other"] == 1.0
    assert d["lift_touched_target"] == 1.0 and d["lift_touched_other"] == 0.5  # the untouched target is left out
    assert d["first_lift_target"] == 0.0  # episode 0 lifted the other object first
    assert d["carries"] == 1.5 and d["t_success"] == 5.0 and d["t_wrong"] is None
