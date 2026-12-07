"""Memory-use analysis of v19 (tacfind/diagnostics/memory_use.py) on hand-made records (numpy only)."""

import numpy as np

from tacfind.diagnostics.memory_use import GRID, bonus, carry_paint, footprint, search

LO, CS = np.zeros(2), np.full(2, 0.1)  # an 8 x 8 grid of 10 cm cells from the origin


def records() -> dict:
    """Two present episodes, 2 objects each: 0 a success (target in cell (1, 1)), 1 never reached (class A)."""
    g2, n = GRID * GRID, 2
    ep = {"outcome": np.array([0, 2]), "scene": np.array([[3, 4], [3, 4]]), "target": np.array([3, 3]),
          "pos0": np.array([[[0.15, 0.15, 0], [0.55, 0.55, 0]]] * n), "radius": np.full((n, 2), 0.02),
          "tcp0": np.zeros((n, 3)), "dmin": np.full((n, 2), 0.3), "t_touch": np.array([[1.0, 0.5], [-1, 2.0]]),
          "t_lift": np.array([[3.0, -1], [-1, -1]]), "on_s": np.zeros((n, 2)), "conf_on_max": np.full((n, 2), -1.0),
          "n_lift": np.array([[2, 0], [0, 0]]), "touched": np.array([2, 1]), "target_touched": np.array([True, False]),
          "picked_slot": np.array([0, -1]), "bins": np.zeros((n, 4)),
          "m_visited": np.zeros((n, g2), bool), "m_contact": np.zeros((n, g2), bool), "m_conf": np.zeros((n, g2)),
          "m_rejected": np.zeros((n, g2), bool), "m_paint": np.zeros((n, g2), bool),
          "m_conf_carry": np.zeros((n, g2), bool), "m_paid": np.array([0.6, 0.3]),
          "m_paid_bins": np.array([[0.3, 0.3, 0, 0], [0.3, 0, 0, 0]]), "m_t_cap": np.array([6.0, -1]),
          "m_rej_entries": np.zeros(n), "m_best_left": np.zeros(n), "m_best_back": np.zeros(n),
          "m_lifts": np.array([2.0, 0]), "m_lifts_best": np.array([1.0, 0])}
    ep["m_visited"][0, :16] = ep["m_visited"][1, :8] = True
    ep["m_contact"][0, [9, 45, 50, 51]] = True  # target cell, other object's cell, two cells of a carry path
    ep["m_paint"][0, [50, 51]] = True
    ep["m_conf"][0, 9], ep["m_conf"][0, 51] = 0.4, 0.8  # the best cell lies on the carry path
    ep["m_conf_carry"][0, 51] = True
    return ep


def test_footprint_marks_the_overlapped_cells_only():
    f = footprint(np.array([[0.15, 0.15], [0.2, 0.05]]), np.array([0.02, 0.01]), LO, CS)
    assert np.flatnonzero(f[0]).tolist() == [9]
    assert sorted(np.flatnonzero(f[1]).tolist()) == [8, 16]  # on the border between cells (1, 0) and (2, 0)


def test_carry_painted_cells_and_the_best_cell_are_attributed():
    c = carry_paint(records(), LO, CS)
    assert c["paint_share"] == 0.5 and c["off_objects"] == 0.5
    assert c["best_from_carry"] == 1.0 and c["touched_n"] == 1
    assert c["best_on_target_touched"] == 0.0 and c["best_on_none_touched"] == 1.0


def test_search_and_bonus_numbers():
    s, b = search(records()), bonus(records())
    assert s["success"] == 0.5 and s["A"] == 0.5 and s["touched_before_pick"] == 2.0 and s["relifts"] == 0.5
    assert s["lift_at_best"] == 0.5 and s["visited_A"] == 8 / 64
    assert b["capped"] == 0.5 and b["t_cap"] == 6.0 and b["bins"] == [0.667, 0.333, 0.0, 0.0]
