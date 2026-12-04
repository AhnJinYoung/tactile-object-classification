"""Evaluation block of the Reports tab (tacfind/report/evaluation.py) from evaluation files built with the real table
code (tacfind/train/find_metrics.py) on synthetic records; numpy and the report code only."""

import json

import numpy as np

from tacfind.report.evaluation import eval_data
from tacfind.train.find_metrics import DEFS, condition_tables, split_tables

NAMES = {0: "ball", 1: "can", 2: "mug", 3: "box", 4: "fork"}


def records(present: bool, n: int = 60, seed: int = 0) -> tuple[dict, dict]:
    """Episodes in scenes [ball, can, mug] (target can if present, else box) and their carries."""
    g = np.random.default_rng(seed)
    outcome = g.choice([0, 1, 2] if present else [1, 2, 3], n)
    slot = np.where(outcome == 0, 1, np.where(outcome == 1, g.integers(0, 3, n), -1))
    ep = {"outcome": outcome, "fail": np.zeros(n, int), "scene": np.tile([0, 1, 2, -1], (n, 1)), "picked_slot": slot,
          "picked": slot, "target": np.full(n, 1 if present else 3), "t_end": g.uniform(3, 20, n),
          "last_contact": g.uniform(0, 20, n), "bins": g.uniform(0, 1, (n, 4)), "touched": g.integers(1, 4, n),
          "lifted": g.integers(0, 2, n), "target_touched": g.random(n) < 0.8, "carries": g.integers(0, 3, n),
          "conf_end": g.random(n), "shape": np.tile([0.1, 0.9, 0.5, np.nan], (n, 1)),
          "sim": g.random((n, 4)), "conf_obj": g.random((n, 4))}
    m = 2 * n
    is_t = (g.random(m) < 0.5) & present
    ev = {"present": np.full(m, present), "is_target": is_t, "accepted": g.random(m) < 0.4,
          "unresolved": g.random(m) < 0.1, "conf0": g.random(m), "conf1": g.random(m), "carry_s": g.random(m),
          "object": g.integers(0, 3, m)}
    return ep, ev


def write_eval(folder, version: str) -> None:
    (folder / "clips").mkdir(parents=True)
    for split in ("train", "heldout"):
        pres, absn = records(True), records(False, seed=1)
        res = {"conditions": {"present_mean": condition_tables(*pres, True, NAMES),
                              "absent_mean": condition_tables(*absn, False, NAMES)},
               "mean": split_tables(pres, absn, NAMES), "label": f"{version} last", "split": split, "worlds": 4,
               "seed": 0, "definitions": DEFS, "episodes_per_world": {"mean": 15, "sampled": 0},
               "clips": [{"file": f"clips/{split}_absent_pick_1.mp4", "split": split, "condition": "absent",
                          "outcome": 1, "target": "box", "picked": "mug", "objects": ["ball", "can", "mug"],
                          "touched": 2, "t_end": 7.5, "why": "the most common confused pair"}]}
        (folder / f"eval_{split}.json").write_text(json.dumps(res, default=float))
    (folder / "clips" / "train_absent_pick_1.mp4").write_bytes(b"\0")  # the held-out clip is missing: left out


def test_find_evaluation_block_with_comparison(tmp_path):
    write_eval(tmp_path / "v15" / "eval", "v15")
    write_eval(tmp_path / "v16" / "eval", "v16")
    block, files = eval_data(tmp_path, "v15", "v16")
    titles = [t["title"] for t in block["tables"]]
    for want in ("Outcomes, target on the table", "Outcomes, target NOT on the table",
                 "Episode-level detection: is the target on the table?", "Search behaviour (mean action)",
                 "Target NOT on the table: is the false pick the most similar object?", "v15 versus v16 (mean action "
                 "unless stated)"):
        assert want in titles, want
    for t in block["tables"]:
        assert t["caption"] and all(len(r["cells"]) == len(t["head"]) for r in t["rows"]), t["title"]
    assert list(files) == ["reports/v15/eval/clips/train_absent_pick_1.mp4"] and len(block["clips"]) == 1
    assert "box" in block["clips"][0]["caption"] and "most common confused pair" in block["clips"][0]["caption"]
    assert any("picks nothing in" in line for line in block["intro"])
    assert str(tmp_path) not in json.dumps(block)


def test_perception_versions_and_ready_tables(tmp_path):
    p = {"scene": 0.9, "sceneHeld": 0.8, "chance": 0.33, "library": 0.55, "libraryHeld": 0.41, "auroc": 0.93,
         "aurocHeld": 0.86, "nTrain": 40, "nHeld": 16}
    block, files = eval_data(tmp_path, "v14", None, p)
    assert block["tables"][0]["rows"][0]["cells"][0] == "0.90 (chance 0.33)" and not files
    assert eval_data(tmp_path, "v12") is None
    (tmp_path / "v12" / "eval").mkdir(parents=True)
    ready = {"intro": ["x"], "tables": [{"title": "T", "caption": "c", "head": ["a"], "rows": [{"head": "r",
                                                                                                 "cells": ["1"]}]}]}
    (tmp_path / "v12" / "eval" / "other.json").write_text(json.dumps(ready))
    assert eval_data(tmp_path, "v12")[0]["tables"][0]["title"] == "T"
