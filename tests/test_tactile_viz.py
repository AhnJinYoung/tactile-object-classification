"""Tactile diagnostic (tacfind/viz/tactile_probe.py): pad frames, the per-step record and its summary (CPU MuJoCo)."""

import numpy as np
from omegaconf import OmegaConf

from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.scene import FINGERS
from tacfind.viz.tactile_probe import bump_scenario, summarize


def test_bump_with_the_back_of_the_hand_senses_nothing(cfg):
    """The back of the open hand pushes a can: hand-object contacts exist, the pad filter keeps none, pads read 0."""
    cfg = plain(cfg)
    cfg.randomize.enabled = False
    vc = OmegaConf.load(REPO / "configs" / "diagnostics" / "tactile_viz.yaml")
    rec, _ = bump_scenario(cfg, vc.bump)
    pads = rec.pads
    assert len(pads) == 5 and all(p["size_mm"].shape == (3,) and 5 < p["size_mm"].max() < 30 for p in pads)
    assert all(np.allclose(p["axes"] @ p["axes"].T, np.eye(3), atol=1e-6) for p in pads)
    s = summarize(rec, vc.stable)
    assert s["hand_object_contacts_max"] > 0 and s["pad_filter_kept_max"] == 0
    assert all(s["pads"][f]["peak_force_n"] == 0 for f in FINGERS)
