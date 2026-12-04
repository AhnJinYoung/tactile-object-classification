"""Tables of the target-finding evaluation (tacfind/train/find_metrics.py) on hand-made records (numpy only)."""

import numpy as np

from tacfind.train.find_metrics import absent_detail, confusion, decisions, detection, rate, threshold_rule

NAMES = {0: "ball", 1: "can", 2: "mug", 3: "box"}


def episodes(outcomes: list[int], picked_slot: list[int], target: int = 3) -> dict:
    """Records of scenes [ball, can, mug] (target lib `target`); shape codes rank mug > can > ball."""
    n = len(outcomes)
    scene = np.tile([0, 1, 2, -1], (n, 1))
    shape = np.tile([0.1, 0.5, 0.9, np.nan], (n, 1))
    sim = np.tile([0.3, 0.8, np.nan, np.nan], (n, 1))  # the mug was never touched
    return {"outcome": np.array(outcomes), "picked_slot": np.array(picked_slot), "scene": scene,
            "picked": np.where(np.array(picked_slot) >= 0, np.array(picked_slot), -1), "target": np.full(n, target),
            "shape": shape, "sim": sim, "conf_obj": sim, "conf_end": np.full(n, 0.4), "fail": np.zeros(n, int)}


def test_rate_and_confusion():
    r = rate(5, 10)
    assert r["rate"] == 0.5 and 0.2 < r["ci"][0] < 0.5 < r["ci"][1] < 0.8 and rate(0, 0)["rate"] is None
    c = confusion(8, 2, 2, 8)
    assert c["precision"] == 0.8 and c["recall"] == 0.8 and abs(c["f1"] - 0.8) < 1e-9 and c["accuracy"] == 0.8
    assert confusion(0, 0, 3, 1)["precision"] is None


def test_detection_pools_present_and_absent():
    pres, absn = {"outcome": np.array([0, 0, 1, 2])}, {"outcome": np.array([1, 2, 2, 3])}
    d = detection(pres, absn)
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (2, 1, 2, 3)
    assert (d["fn_wrong_pick"], d["fn_no_pick"], d["tn_other"]) == (1, 1, 1) and d["accuracy"] == 5 / 8


def test_decisions_and_threshold_rule():
    ev = {"is_target": np.array([True, True, False, False, False]), "accepted": np.array([True, False, True, False,
                                                                                         False]),
          "unresolved": np.array([False, False, False, False, True]), "conf0": np.array([0.6, 0.3, 0.1, 0.05, 0.9]),
          "conf1": np.array([0.7, 0.5, 0.15, 0.1, 0.9])}
    d = decisions(ev)
    assert (d["tp"], d["fp"], d["fn"], d["tn"], d["unresolved"]) == (1, 1, 1, 1, 1)
    t = threshold_rule(ev)
    assert t["conf1"]["auroc"] == 1.0 and t["conf1"]["best"]["f1"] == 1.0 and 0.15 < t["conf1"]["best"]["threshold"]
    assert (t["conf0"]["fixed"]["tp"], t["conf0"]["fixed"]["fp"]) == (2, 0)


def test_absent_detail_ranks_the_false_pick():
    """Picks of the can: shape rank 2 of 3 scene objects, touch rank 1 of the 2 touched; the mug pick has no touch
    value (never touched in the window), so it is left out of the touch ranks."""
    d = absent_detail(episodes([1, 1, 2], [1, 2, -1]), NAMES)
    assert d["false_picks"] == 2 and d["most_similar_shape"]["k"] == 1 and d["most_similar_shape"]["n"] == 2
    assert abs(d["most_similar_shape"]["chance"] - 1 / 3) < 1e-9
    assert d["most_similar_touch"]["n"] == 1 and d["most_similar_touch"]["k"] == 1
    assert d["top_pairs"][0]["absent"] == "box" and d["top_pairs"][0]["count"] == 1
