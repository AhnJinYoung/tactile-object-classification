"""Check 4 of the hand prior (tacfind/diagnostics/prior_grasps*.py) without DexYCB data: rigid fits and one trial."""

import numpy as np
import pytest
from omegaconf import OmegaConf

from tacfind.diagnostics.prior_grasps import rotation
from tacfind.diagnostics.prior_grasps_fit import kabsch, nearest, register
from tacfind.diagnostics.prior_grasps_sim import LIFT, HandScene, held, lift_acceleration, lift_height, upright
from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.objects import LibObject, Part, surface_cloud

R = rotation(np.array([0.3, -0.5, 0.2, 0.7]))
T = np.array([0.1, -0.2, 0.3])


def test_kabsch_recovers_a_rigid_motion_and_ignores_points_without_weight():
    p = np.random.default_rng(0).normal(size=(21, 3))
    q, w = p @ R.T + T, np.ones(21)
    q[3], w[3] = 9.0, 0.0
    r, t = kabsch(p, q, w)
    assert np.allclose(r, R) and np.allclose(t, T) and np.isclose(np.linalg.det(r), 1)


def test_register_finds_an_lblock_in_another_frame():
    rng = np.random.default_rng(0)
    parts = (Part("box", (0.04, 0.01, 0.02), (0.0, -0.02, 0.0)), Part("box", (0.01, 0.03, 0.02), (-0.03, 0.0, 0.0)))
    a, b = (surface_cloud(parts, 8000, rng)[:, :3].astype(float) for _ in range(2))
    r, t = register(a, b @ R.T + T, n=800)
    assert np.abs(r - R).max() < 0.02 and np.linalg.norm(t - T) < 1e-3
    assert nearest(a @ r.T + t, b @ R.T + T)[0].mean() < 1.5e-3


def test_lift_profile_and_upright():
    t = np.linspace(0, 1, 2001)
    speed = np.cumsum([lift_acceleration(x) for x in t]) * (t[1] - t[0])
    assert lift_height(0) == 0 and lift_height(2) == pytest.approx(LIFT)
    assert speed.sum() * (t[1] - t[0]) == pytest.approx(LIFT, rel=1e-2) and abs(speed[-1]) < 1e-3
    up = R[2]
    assert np.allclose(upright(up) @ up, [0, 0, 1])


def test_trial_holds_a_ball_in_the_fist_and_drops_it_from_the_open_hand():
    cfg = plain(OmegaConf.load(REPO / "configs/env/bin.yaml"))
    cfg.contact, cfg.hand.self_contact, cfg.hand_force_cap = "stiff", True, 0.9
    part = (Part("sphere", (0.03,)),)
    ball = LibObject("ball", part, 0.05, surface_cloud(part, 512, np.random.default_rng(0)))
    sim = HandScene(cfg, ball)
    fist = np.where(sim.flex, 0.9, 0.0)
    down = np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])  # palm normal (x) down, fingers (z) horizontal
    at = -down @ np.array([0.055, 0.0, 0.13])  # the ball sits in front of the fingers' first links
    up = np.array([0.0, 0.0, 1.0])
    closed, opened = (sim.run(down, at, up, q, 0.3) for q in (fist, np.zeros(22)))
    assert closed["weld_drift"] < 1e-3 and held(closed, 0.05), closed
    assert closed["digits_release"] == 5
    assert not held(opened, 0.05) and opened["moved"] > 0.5, opened
