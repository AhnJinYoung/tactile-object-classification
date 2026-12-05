"""Panels of the find-eval clips (tacfind/viz/find_clips.py, find_panels.py) on a hand-made episode (no rendering)."""

import numpy as np
import torch

from tacfind.viz import find_panels as fp
from tacfind.viz.find_clips import ClipWriter, end_text, runs

NAMES = {10: "ball", 11: "can", 12: "mug", 13: "box"}


def writer() -> ClipWriter:
    """A ClipWriter without env or renderer: library [ball, can, mug, box], shape codes = identity."""
    w = object.__new__(ClipWriter)
    w.names, w.split, w.version, w.actor = NAMES, "train", "v15", "perception"
    w.dt, w.hold_time, w.lib, w.shape = 0.05, 2.0, [10, 11, 12, 13], np.eye(4)
    return w


def frames(n: int = 40) -> list[dict]:
    """World 0 of 2 touches the can (frames 5-14, carried 10-14), then the mug (20-39, carried 30-39)."""
    out = []
    for k in range(n):
        touched = 11 if 5 <= k < 15 else 12 if k >= 20 else -1
        up = [False, 10 <= k < 15, k >= 30, False]
        cos = torch.tensor([[0.1, 0.6, 0.3, 0.2 + k / 100]] * 2)
        out.append({"t": torch.tensor([2 * k + 2] * 2), "conf": torch.full((2,), k / n), "touched": torch.tensor(
            [touched, -1]), "hold": torch.zeros(2), "up": torch.tensor([up, [False] * 4]), "cos_lib": cos,
            "z_diff": torch.randn(2, 8), "on": torch.tensor([True, True]), "ep": torch.zeros(2, dtype=torch.long)})
    return out


ROW = {"scene": np.array([10, 11, 12, -1]), "target": 13, "present": False, "outcome": 1, "picked": 12,
       "t_end": 4.0, "last_contact": 4.0}


def test_runs_and_end_text():
    assert runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 2), (4, 4)] and runs(np.zeros(3, bool)) == []
    nm = NAMES.get
    assert end_text(ROW, nm)[:2] == ("false pick", "FALSE PICK: mug (the target is not on the table)")
    assert writer().episode(frames(), 0, ROW, 2)["end_short"] == "FALSE PICK: mug"
    assert end_text(ROW | {"outcome": 2}, nm)[0] == "correct rejection"
    assert end_text(ROW | {"outcome": 2, "present": True, "t_end": 20.0}, nm)[1] == \
        "NO PICK by the 20 s limit (timeout)"


def test_episode_series_and_frame():
    ep = writer().episode(frames(), 0, ROW, 2)
    assert ep["steps"] == 40 and ep["scene"] == [10, 11, 12] and ep["target_name"] == "box"
    assert ep["events"] == [(10, "lift"), (15, "release"), (30, "lift"), (39, "pick")]
    assert ep["spans"] == [(10, 14, False), (30, 39, False)]
    assert ep["lifts"][-1].tolist() == [0, 1, 1] and ep["seen"][-1].tolist() == [False, True, True]
    assert ep["src"][17] == 14 and ep["carried_obj"][12] == 11 and ep["carried_obj"][17] == -1
    assert np.isnan(ep["touch_cos"][3, 1]) and np.allclose(ep["touch_cos"][17, 1], 0.34)  # held after contact
    assert ep["shape_scene"].tolist() == [0, 0, 0]
    assert ep["contact_note"] == "last contact at 4.0 s"  # a pick: no "searched to the end"
    nopick = writer().episode(frames(), 0, ROW | {"outcome": 2, "t_end": 8.0}, 2)
    assert nopick["contact_note"] == "last contact at 4.0 s, searched to the end" and nopick["events"][-1][1] == "lift"
    for k in (0, 17, 39):
        assert fp.frame(ep, k, [np.zeros((296, 416, 3), np.uint8)] * 3).shape == (fp.H, fp.W, 3)


def test_scene_set_panels():
    """A v18 scene-set episode: b_k per scene object (NaN = empty slot) and (p_target, margin) reach the panels."""
    fs = frames()
    for k, f in enumerate(fs):
        f["b_scene"] = torch.tensor([[0.2, 0.5 + k / 100, 0.7, float("nan")]] * 2)
        f["rel"] = torch.tensor([[0.3, -0.4, 0.7, -0.1]] * 2)
    w = writer()
    w.version, w.actor = "v18", "scene set"
    ep = w.episode(fs, 0, ROW, 2)
    assert ep["b_scene"].shape == (40, 3) and np.allclose(ep["b_scene"][10], [0.2, 0.6, 0.7])
    assert ep["rel"].shape == (40, 4) and ep["blind_note"] == ""
    for k in (0, 17, 39):
        assert fp.frame(ep, k, [np.zeros((296, 416, 3), np.uint8)] * 3).shape == (fp.H, fp.W, 3)
