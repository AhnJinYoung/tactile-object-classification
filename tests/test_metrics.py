"""Tests of the logged perception metrics (tacfind/train/metrics.py) on hand-computable cases."""

import math

import torch
from pytest import approx

from tacfind.train.metrics import auroc, object_share, perception_metrics, scene_mask


def test_auroc_hand_cases():
    score = torch.tensor([0.9, 0.8, 0.3, 0.3, 5.0])
    pos = torch.tensor([True, False, True, False, True])
    valid = torch.tensor([True, True, True, True, False])
    # positives 0.9, 0.3 vs negatives 0.8, 0.3: pairs (0.9>0.8) 1, (0.9>0.3) 1, (0.3<0.8) 0, (0.3=0.3) 0.5 -> 2.5 / 4
    assert auroc(score, pos, valid).item() == 0.625
    assert math.isnan(auroc(score, torch.ones(5, dtype=torch.bool), valid).item())  # no negatives


def test_scene_mask_and_share():
    lib_pos = torch.tensor([0, -1, 1, 2])  # library entry 1 belongs to the other split
    scene = torch.tensor([[0, 2, -1], [3, 1, -1]])
    assert scene_mask(scene, lib_pos, 3).tolist() == [[True, True, False], [False, False, True]]
    assert object_share(torch.tensor([0, 0, 2, -1]), 3).tolist() == approx([2 / 3, 0.0, 1 / 3])


def test_perception_metrics_hand_case():
    z_lib = torch.eye(3)
    e_touch = torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.0, 0.1], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    label = torch.tensor([0, 2, 1, -1])  # row 1 is closest to 0 overall, but 0 is not in its scene
    scene = torch.tensor([[1, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=torch.bool)
    out = perception_metrics(e_touch, z_lib, label, scene, conf_logit=torch.tensor([2.0, -1.0, 0.0, 9.0]),
                             is_target=torch.tensor([True, False, False, True]),
                             contact_s=torch.tensor([0.5, 2.0, 6.0, 0.0]), n_points=torch.tensor([4, 6, 8, 0]))
    assert out["acc/top1_library"].item() == approx(2 / 3) and out["acc/top1_scene"].item() == 1.0
    assert math.isclose(out["acc/chance_scene"].item(), (1 / 2 + 1 / 2 + 1 / 3) / 3, rel_tol=1e-6)
    assert out["conf/auroc_target"].item() == 1.0 and out["data/touch_points"].item() == 6.0
    assert out["ctime/top1_library_0-1s"].item() == 1.0 and out["ctime/top1_library_1-3s"].item() == 0.0
    assert math.isnan(out["ctime/top1_library_3-5s"].item()) and out["ctime/top1_library_5s+"].item() == 1.0
