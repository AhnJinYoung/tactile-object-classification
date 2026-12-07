"""Panels of the find-eval clips (tacfind/viz/find_clips.py, find_panels.py) on a hand-made episode (no rendering)."""

import numpy as np
import torch

from tacfind.viz import find_panels as fp
from tacfind.viz.find_clips import ClipWriter, end_text, runs

NAMES = {10: "ball", 11: "can", 12: "mug", 13: "box"}


def writer() -> ClipWriter:
    """A ClipWriter without env or renderer: library [ball, can, mug, box]."""
    w = object.__new__(ClipWriter)
    w.names, w.split, w.version, w.actor = NAMES, "train", "v15", "perception"
    w.dt, w.lib = 0.05, [10, 11, 12, 13]
    return w


def frames(n: int = 40) -> list[dict]:
    """World 0 of 2 touches the can (frames 5-14, carried 10-14), then the mug (20-39, carried 30-39)."""
    out = []
    for k in range(n):
        touched = 11 if 5 <= k < 15 else 12 if k >= 20 else -1
        up = [False, 10 <= k < 15, k >= 30, False]
        cos = torch.tensor([[0.1, 0.6, 0.3, 0.2 + k / 100]] * 2)
        out.append({"t": torch.tensor([2 * k + 2] * 2), "conf": torch.full((2,), k / n), "touched": torch.tensor(
            [touched, -1]), "up": torch.tensor([up, [False] * 4]), "cos_lib": cos, "on": torch.tensor([True, True]),
            "ep": torch.zeros(2, dtype=torch.long)})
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
    assert ep["src"][3] == -1 and ep["src"][17] == 14 and ep["src"][25] == 25  # last contact frame
    assert ep["order"][14].tolist() == [1, 3, 2, 0]  # can 0.6, box 0.34, mug 0.3, ball 0.1
    assert ep["contact_note"] == "last contact at 4.0 s"  # a pick: no "searched to the end"
    nopick = writer().episode(frames(), 0, ROW | {"outcome": 2, "t_end": 8.0}, 2)
    assert nopick["contact_note"] == "last contact at 4.0 s, searched to the end" and nopick["events"][-1][1] == "lift"
    for k in (0, 17, 39):
        assert fp.frame(ep, k, [np.zeros((296, 416, 3), np.uint8)] * 3).shape == (fp.H, fp.W, 3)


def test_scene_set_panels():
    """A v18 scene-set episode: (p_target, margin) reach the confidence panel's note line."""
    fs = frames()
    for f in fs:
        f["rel"] = torch.tensor([[0.3, -0.4, 0.7, -0.1]] * 2)
    w = writer()
    w.version, w.actor = "v18", "scene set"
    ep = w.episode(fs, 0, ROW, 2)
    assert ep["rel"].shape == (40, 4) and ep["blind_note"] == "" and "rel" not in writer().episode(frames(), 0, ROW, 2)
    for k in (0, 17, 39):
        assert fp.frame(ep, k, [np.zeros((296, 416, 3), np.uint8)] * 3).shape == (fp.H, fp.W, 3)


def test_two_panels_fill_the_band_below_the_views():
    """Below the views only the confidence and top-5 panels, side by side down to the frame's bottom margin."""
    ep = writer().episode(frames(), 0, ROW, 2)
    img = fp.frame(ep, 17, [np.zeros((296, 416, 3), np.uint8)] * 3)
    top = fp.HEAD + 4 + 296 + fp.GAP
    assert (img[top + 2, fp.GAP + 20] == fp.PANEL).all() and (img[top + 2, fp.W // 2 + 20] == fp.PANEL).all()
    assert (img[fp.H - fp.GAP - 3, fp.W // 4] == fp.PANEL).all() and (img[fp.H - fp.GAP - 3, 3 * fp.W // 4] ==
                                                                        fp.PANEL).all()
