"""Perception trace (tacfind/viz/trace.py, trace_export.py): the matcher's intermediates reproduce its outputs, the
int8 code round-trips, the episode choice, and two traced steps of the v14 preset on the CPU backend with a clip."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from tacfind.networks.model import TacFind  # noqa: E402
from tacfind.spec import EnvSpec  # noqa: E402
from tacfind.viz.trace import StepLog, episodes, matcher_trace, pick, window_trace  # noqa: E402
from tacfind.viz.trace_export import dequantize, quantize, render_clip, target_cloud  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
torch.set_num_threads(4)


@pytest.mark.parametrize("matcher", ["latent", "points"])
def test_matcher_trace_reproduces_the_matcher(matcher):
    groups = dict(touch_encoder="cnn1d", target_encoder="point_transformer", matcher=matcher, policy="mlp")
    cfg = OmegaConf.merge(OmegaConf.load(CONFIGS / "scale" / "small.yaml"), {"history": 10},
                          {g: OmegaConf.load(CONFIGS / g / f"{n}.yaml") for g, n in groups.items()})
    torch.manual_seed(0)
    model, B, L = TacFind(cfg, EnvSpec(obs_dim=24, priv_dim=5)).eval(), 3, 50
    z = torch.randn(B, model.matcher.confidence.head.in_features)
    pts = torch.cat([0.05 * torch.randn(B, L, 3), torch.randn(B, L, 3), torch.rand(B, L, 2)], -1)
    mask = torch.rand(B, L) < 0.3
    mask[:, 0] = True
    code = model.encode_target(torch.cat([0.05 * torch.randn(B, 192, 3), torch.randn(B, 192, 3)], -1))
    ref, tr = model.matcher(z, pts, mask, code), matcher_trace(model, z, pts, mask, code)
    assert torch.allclose(tr["conf_logit"], ref["conf_logit"], atol=1e-5)
    assert torch.allclose(tr["z_diff"], ref["z_diff"], atol=1e-5)
    bias = model.matcher.confidence.head.bias
    assert torch.allclose(tr["contrib"].sum(1) + bias, tr["conf_logit"], atol=1e-4)  # additive shares of the logit
    M, T = code.tokens.shape[1], tr["tokens"].shape[1]
    assert tr["attn"].shape == (B, M, T) and torch.allclose(tr["attn"].sum(-1), torch.ones(B, M), atol=1e-5)
    assert (tr["attn"] * ~tr["token_mask"][:, None]).abs().max() == 0  # padded touch tokens get no weight
    assert tr["explained"].shape == tr["residual"].shape == (B, M)


def test_int8_code_round_trip():
    x = np.linspace(-3, 2, 60).reshape(3, 4, 5)
    code = quantize(x)
    assert code["shape"] == [3, 4, 5] and np.abs(dequantize(code) - x).max() <= code["scale"] / 2 + 1e-6
    assert quantize(np.zeros(4))["scale"] == 1.0


def test_pick_takes_the_median_episode_of_a_kind():
    base = {"scene": [1, 2, 3], "b_max": 0.0}
    eps = [base | {"kind": "target", "hold_b_hat": v, "world": i} for i, v in enumerate([0.9, 0.5, 0.7])]
    eps += [base | {"kind": "distractor", "hold_b_hat": 0.1, "world": 7, "b_max": 0.3},  # target touched: not clean
            base | {"kind": "distractor", "hold_b_hat": 0.2, "world": 8, "scene": [1, 2]},  # under 3 objects
            base | {"kind": "distractor", "hold_b_hat": 0.05, "world": 9}]
    ep, stats = pick(eps, "target")
    assert ep["world"] == 2 and stats["n"] == 3 and stats["median"] == pytest.approx(0.7)
    assert pick(eps, "distractor")[0]["world"] == 9 and pick([], "target") == (None, {"n": 0})


def test_traced_steps_of_the_v14_preset(tmp_path):
    if not all((REPO / "third_party" / d).is_dir() for d in ("sharpa", "mujoco_menagerie", "ycb")):
        pytest.skip("robot / object assets missing: run scripts/fetch_assets.py")
    from tacfind.train.stages import Stage
    from tacfind.viz.showcase import build
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        cfg = compose("config", ["+experiment=perception_latent", "device=cpu", "env.sim=cpu", "env.bank_size=4",
                                 "rollout_steps=2", "wandb.enabled=false", "init_from=null"])
    tr = build(cfg, "train", 2, {"env.objects.sets": None, "heldout_probe.every": 0,
                                 "env.render.view_size": [64, 48]})
    code, log = tr.model.encode_target(tr.clouds), StepLog(tr.env)
    tr.obs = tr.env.reset()
    tr._store_obs(tr.T + tr.H - 1, tr.obs, None)
    tr.collect(Stage("trace", "policy", 0, [], {}, 0.0, 1, 2), 0)
    log.close()
    steps = [window_trace(tr, t, code) for t in (1, 2)]
    s, M = steps[-1], code.tokens.shape[1]
    assert len(log.rows) == 2 and s["attn"].shape == (2, M, 8) and s["z_touch"].shape == (2, 128)
    assert ((s["b_hat"] >= 0) & (s["b_hat"] <= 1)).all() and s["pad_pos"].shape == (2, 5, 3)
    assert ((s["scene"] >= 0) == s["sim"].isfinite()).all()
    assert s["sim_lib"].shape == (2, len(tr.clouds))  # the scene's cosines are columns of the library's
    filled = s["scene"][0] >= 0
    assert torch.allclose(s["sim"][0][filled], s["sim_lib"][0][tr.lib_pos[s["scene"][0][filled]]])
    assert episodes(steps, log) == []  # nothing lifted in two steps
    views = render_clip(tr, log, 0, 2, tmp_path / "c.mp4")
    assert views == list(cfg.env.render.showcase_views) and (tmp_path / "c.mp4").stat().st_size
    cloud = target_cloud(tr.clouds[0].float(), code[0])
    assert len(cloud["xyz"]) == len(cloud["token"]) and max(cloud["token"]) < M
    tr.close()
