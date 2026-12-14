"""Light tests of the softness pieces: the rigidity scale, the K5 table's coverage of the GSO parts, the contact map
(`tacfind/envs/softness.py`) and the hand torque limits (`tacfind/envs/proprio.py`)."""

import math

import numpy as np
import pytest
import torch
import yaml

from tacfind.assets import rigidity
from tacfind.envs import gso, proprio
from tacfind.envs.softness import IMP, RIGID_IMP, contact_params, load_share, rigid_stiffness

PARTS = rigidity.REPO / "configs" / "objects" / "gso67_parts.yaml"


def test_rigidity_scale_ends_and_inverse():
    r = rigidity.rigidity(np.array([0.01, 0.05, 1.0, 30.0, 100.0, np.inf]))
    assert r[0] == 0 and r[1] == pytest.approx(0) and r[3] == pytest.approx(1) and r[4] == 1 and r[5] == 1
    assert 0 < r[2] < 1 and np.all(np.diff(r) >= 0)
    x = np.linspace(0, 1, 7)
    assert rigidity.rigidity(rigidity.k5_of(x)) == pytest.approx(x)
    t = torch.tensor([0.05, 3.0, float("inf")])
    assert rigidity.rigidity(t).tolist() == pytest.approx(rigidity.rigidity(t.numpy()).tolist(), abs=1e-6)


def test_k5_table_covers_every_object_and_part():
    table, scale = rigidity.load()
    parts = yaml.safe_load(PARTS.read_text())["objects"]
    assert sorted(table) == sorted(gso.names()) == sorted(parts) and len(table) == 67
    for name, spec in parts.items():
        assert list(table[name]) == list(spec["parts"]), name
        for nom, lo, hi in table[name].values():
            assert (math.isinf(nom) and math.isinf(lo) and math.isinf(hi)) or 0 < lo <= nom <= hi, name
    assert scale == {"soft": 0.05, "rigid": 30.0}


def test_contact_map_stiffness_and_rigid_preset():
    k5 = torch.tensor([0.1, 3.0, 30.0, 500.0, float("inf")], dtype=torch.float64)
    iw = torch.full_like(k5, 1 / 0.2)  # a 200 g object
    ref, imp, rigid = contact_params(k5, iw, 0.004)
    assert rigid.tolist() == [False, False, False, True, True]
    assert ref[rigid].tolist() == [[0.004, 1.0]] * 2 and imp[rigid].tolist() == [list(RIGID_IMP)] * 2
    soft = ~rigid
    per_contact = -ref[soft, 0] / ((1 - IMP) * (iw[soft] + 3.35))  # N/m: the static penetration law
    assert per_contact * load_share(iw[soft]) == pytest.approx(k5[soft] * 1e3)
    assert (imp[soft, 0] == IMP).all() and (ref[soft, 1] < 0).all()
    assert (per_contact < rigid_stiffness(iw[soft] + 3.35, 0.004)).all()  # never stiffer than the rigid preset


def test_load_share_between_tip_and_series_limits():
    s = load_share(torch.tensor([1 / 2.3, 1 / 0.005]))
    assert 1.5 < s[1] < s[0] < 3.0


def test_vendor_effort_and_cap():
    assert proprio.effort("hand/right_index_DIP") == pytest.approx(0.189369)
    assert proprio.effort("right_thumb_CMC_FE") == 3.3 and proprio.effort("right_pinky_CMC") == 0.5285
    assert proprio.effort("right_middle_MCP_AA") == 1.864 and proprio.effort("right_thumb_IP") == 0.638

