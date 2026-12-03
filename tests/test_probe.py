"""Frozen-representation probe (tacfind/train/probe_heads.py, probe_features.py): separable clusters are named almost
perfectly, shuffled labels give chance, the world split leaks no world, the rank AUROC matches the pairwise one, the
per-class cap, and the raw window summary."""

import json
import math

import torch

from tacfind.train import metrics
from tacfind.train.probe_features import cap_per_class, raw_features, score
from tacfind.train.probe_heads import auroc, class_metrics, knn_scores, probe, split_by_world

torch.set_num_threads(4)


def clusters(n_cls: int, per_world: int = 20, worlds: int = 200, dim: int = 16, spread: float = 0.3, seed: int = 0):
    """Samples of Gaussian clusters around random class centres; every world draws its own classes."""
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(n_cls, dim, generator=g) * 3
    world = torch.arange(worlds).repeat_interleave(per_world)
    y = torch.randint(0, n_cls, (len(world),), generator=g)
    return centres[y] + spread * torch.randn(len(y), dim, generator=g), y, world


def test_split_by_world_has_no_leakage():
    world = torch.randint(0, 50, (2000,))
    test = split_by_world(world, 0.2, 0)
    assert not set(world[test].tolist()) & set(world[~test].tolist())
    assert len(world[test].unique()) == 10
    assert torch.equal(test, split_by_world(world, 0.2, 0))  # deterministic


def test_separable_clusters_are_named():
    x, y, world = clusters(10)
    r = probe(x, y, world, split_by_world(world, 0.2, 0), 10, 0, ctime=torch.rand(len(y)) * 6, confusion=True)
    assert r["linear"]["top1"] > 0.99 and r["knn"]["k20"]["top1"] > 0.99 and r["knn"]["k1"]["top1"] > 0.99
    assert r["linear"]["balanced"] > 0.99 and r["linear"]["top3"] == 1.0
    conf = torch.tensor(r["linear"]["confusion"])
    assert conf.shape == (10, 10) and conf.sum() == split_by_world(world, 0.2, 0).sum()
    assert set(r["linear"]["by_ctime"]) == {"0-1s", "1-3s", "3-5s", "5s+"}


def test_shuffled_labels_give_chance():
    x, y, world = clusters(10)
    y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(1))]
    r = probe(x, y, world, split_by_world(world, 0.2, 0), 10, 0)
    assert abs(r["linear"]["top1"] - 0.1) < 0.04 and abs(r["knn"]["k20"]["top1"] - 0.1) < 0.04


def test_binary_task_reports_auroc():
    x, y, world = clusters(4)
    pos = (y == 0).long()
    r = probe(x, pos, world, split_by_world(world, 0.2, 0), 2, 0)
    assert r["linear"]["auroc"] > 0.99 and r["knn"]["k20"]["auroc"] > 0.99
    r = probe(torch.randn(len(y), 8), pos, world, split_by_world(world, 0.2, 0), 2, 0)
    assert abs(r["linear"]["auroc"] - 0.5) < 0.08


def test_rank_auroc_matches_pairwise():
    score = torch.tensor([0.9, 0.8, 0.3, 0.3, 0.1, 0.3])
    pos = torch.tensor([True, False, True, False, False, True])
    ref = metrics.auroc(score, pos, torch.ones(6, dtype=torch.bool)).item()
    assert math.isclose(auroc(score, pos), ref, abs_tol=1e-6)
    assert math.isnan(auroc(score, torch.zeros(6, dtype=torch.bool)))


def test_knn_votes_and_class_metrics():
    xt, yt = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]), torch.tensor([0, 0, 1])
    s = knn_scores(xt, yt, torch.tensor([[1.0, 0.05], [0.05, 1.0]]), 2, ks=(1, 3))
    assert s[1].argmax(1).tolist() == [0, 1] and s[3].argmax(1).tolist() == [0, 1]  # weighted: one close beats two far
    assert 0 < s[3][1, 0] < 0.3 and s[1][1, 0] == 0
    m = class_metrics(torch.eye(3)[[0, 1, 1]], torch.tensor([0, 1, 2]), 3, 2, confusion=True)
    assert math.isclose(m["top1"], 2 / 3, abs_tol=1e-6) and m["confusion"] == [[1, 0, 0], [0, 1, 0], [0, 1, 0]]
    assert m["per_class"] == [1.0, 1.0, 0.0] and math.isclose(m["balanced"], 2 / 3, abs_tol=1e-6)


def test_cap_per_class():
    y = torch.tensor([0] * 50 + [1] * 5 + [2] * 20)
    keep = cap_per_class(y, 10, 0)
    assert torch.bincount(y[keep]).tolist() == [10, 5, 10]


def test_raw_features_of_a_window():
    B, H, D = 2, 4, 30
    hist_mask = torch.tensor([[True] * 4, [False, False, True, True]])
    pts = torch.zeros(B, H, 5, 8)
    pts[0, :, 1, 6] = torch.tensor([1.0, 2.0, 3.0, 2.0])  # index pad force over the window, N
    mask = pts[..., 6] > 0
    obs = torch.zeros(B, H, D)
    obs[0, :, 5] = torch.tensor([0.0, 1.0, 0.0, 1.0])
    w = {"hist_mask": hist_mask, "touch_pts": pts.flatten(1, 2), "touch_mask": mask.flatten(1), "obs_hist": obs}
    f = raw_features(w, slice(5, 27))
    assert f.shape == (B, 59)
    assert f[0, 1] == 2.0 and f[0, 6] == 3.0 and f[0, 11] == 1.0  # mean force, max force, contact share
    assert f[0, 15] == 0.5 and f[0, 37] == 0.5 and f[1].abs().sum() == 0  # joint mean and std


def test_score_and_report_block(tmp_path):
    from tacfind.report.probe import import_probe, probe_data

    result = {"label": "fake", "settings": {"stride": 4, "cap": 100, "test_frac": 0.2}}
    for split, n_cls in (("train", 6), ("heldout", 4)):
        x, y, world = clusters(n_cls, per_world=10, worlds=60)
        g = torch.Generator().manual_seed(2)
        target = torch.randint(0, n_cls, (len(y),), generator=g)
        d = {"label": y, "world": world, "episode": torch.zeros_like(y), "ctime": torch.rand(len(y), generator=g) * 6,
             "is_target": y == target, "z_touch": x, "raw": torch.randn(len(y), 5, generator=g)}
        for v in ("v13", "v14"):
            d |= {f"e_touch:{v}": x, f"z_diff:{v}": torch.cat([x, (y == target)[:, None].float()], 1),
                  f"e_touch_random:{v}": x @ torch.randn(16, 16, generator=g),
                  f"conf_logit:{v}": (y == target).float() + 0.1 * torch.randn(len(y), generator=g)}
        result[split] = score(d, n_cls, [f"obj_{i}" for i in range(n_cls)], ["v13", "v14"], 0)
        assert result[split]["t2"]["z_diff:v14"]["linear"]["auroc"] > 0.95
        assert result[split]["conf_head"]["v13"] > 0.95 and abs(result[split]["sanity_shuffled"]["linear_top1"]
                                                                 - 1 / n_cls) < 0.15
        assert "e_touch_random:v13" in result[split]["t1"] and "e_touch_random:v13" not in result[split]["t2"]
    src = tmp_path / "out"
    src.mkdir()
    (src / "probe.json").write_text(json.dumps(result))
    data, files = probe_data(import_probe(src, "v9", tmp_path / "store"), "reports/v9/probe")
    assert set(files) == {f"reports/v9/probe/probe_{k}.webp" for k in
                          ("objects", "confusion_train", "confusion_heldout", "ctime")}
    assert all(p.is_file() for p in files.values())
    tr = data["train"]
    assert tr["classes"] == 6 and tr["top"] == "top3" and len(tr["t1"]) == 8 and len(tr["worst"]) == 5
    assert tr["t1"][0]["feature"] == "z_touch" and {"k1", "k5", "k20"} <= set(tr["t1"][0]["knn"])
    assert probe_data(tmp_path / "missing", "x") is None
