"""Checkpoint player (`scripts/view.py --run`) without a desktop: a fake window handle stands in for MuJoCo's viewer.
Plus the browser viewer's address: loopback only."""

import contextlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import glfw
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from tacfind.envs.bin_env import BinEnv
from tacfind.viz.live import LiveViewer
from tacfind.viz.run_policy import RunPolicy, run_config
from tacfind.viz.showcase import build
from tacfind.viz.window import WindowViewer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from view import reset_world, run as view_loop  # noqa: E402


def save(run: Path, model, it: int, mtime: int) -> None:
    path = run / "ckpt" / "last.pt"
    torch.save({"model": model.state_dict(), "stage": "collector", "iter": it, "env_steps": it * 10**6}, path)
    os.utime(path, (mtime, mtime))


@pytest.fixture
def policy(cfg, tmp_path):
    """RunPolicy on a small, randomly initialised collector run with 2 worlds."""
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        c = compose("config", ["+experiment=blind_firm_grip_ycb_scratch", "device=cpu", "env.sim=cpu",
                               "env.bank_size=4", "wandb.enabled=false", "init_from=null", "policy.hidden=[32,32]"])
    (tmp_path / "ckpt").mkdir()
    OmegaConf.save(c, tmp_path / "config.yaml", resolve=True)
    with pytest.raises(FileNotFoundError):
        RunPolicy(tmp_path, run_config(tmp_path, []), "train", 2)
    source = build(run_config(tmp_path, []), "train", 2, {})
    save(tmp_path, source.model, 1, 1000)
    source.close()
    p = RunPolicy(tmp_path, run_config(tmp_path, ["env.timeout=0.25"]), "train", 2, period=0.0)
    yield p
    p.trainer.close()


def test_reload_window_and_reset(policy, monkeypatch):
    env, model = policy.env, policy.trainer.model
    assert "iteration 1, 1.0 M" in policy.label and env.pregrasp is None
    # window: keys, painted objects, overlay
    texts = []
    window = SimpleNamespace(is_running=lambda: True, lock=contextlib.nullcontext, sync=lambda state_only: None,
                             cam=SimpleNamespace(lookat=np.zeros(3)), close=lambda: None, set_texts=texts.append)
    monkeypatch.setattr("tacfind.viz.window.glfw.init", lambda: True)
    monkeypatch.setattr("tacfind.viz.window.mujoco.viewer.launch_passive", lambda *a, **k: window)
    with WindowViewer(env, "policy", policy.status) as viewer:
        view_loop(env, viewer, {"policy": policy.act}, seconds=2.0)  # episodes of 0.25 s: they restart by themselves
        assert policy.episodes >= 2 and "successes" in texts[-1][2]
        viewer.keys.put(glfw.KEY_RIGHT), viewer.keys.put(glfw.KEY_BACKSPACE), viewer.keys.put(glfw.KEY_SPACE)
        cmd = viewer.sync()
        assert cmd.world == 1 and cmd.resets == [1] and cmd.paused and "PAUSED" in texts[-1][3]
        assert (viewer.model.geom_dataid == env.fields["geom_dataid"][1]).all()
        np.testing.assert_allclose(viewer.data.qpos, env.sim.qpos[1].numpy(), atol=1e-6)
        assert viewer.sync().resets == []
    # a reset from the viewer clears that world's history only, and shows the policy the new episode
    obs = env.reset()
    for _ in range(3):
        obs, *_ = env.step(policy.act(obs))
    reset_world(env, obs, 1)
    policy.act(obs)
    w = policy.trainer.buf.window(torch.zeros(2, dtype=torch.long), torch.arange(2))
    assert w["hist_mask"].sum(1).tolist() == [4, 1]
    torch.testing.assert_close(w["obs_hist"][1, -1], obs["o"][1])
    # a torn file is skipped, the next good one is loaded between two steps
    path = policy.run / "ckpt" / "last.pt"
    good = path.read_bytes()
    path.write_bytes(good[:5000])
    policy.act(obs)
    assert "iteration 1," in policy.label
    with torch.no_grad():
        before = model.policy.log_std.clone()
        model.policy.log_std += 1.0
    save(policy.run, model, 7, 2000)
    with torch.no_grad():
        model.policy.log_std.copy_(before)
    policy.act(obs)
    assert "iteration 7, 7.0 M" in policy.label
    torch.testing.assert_close(model.policy.log_std, before + 1.0)


def test_browser_viewer_is_loopback_only(cfg):
    env = BinEnv(cfg, 2, history=30, device="cpu", seed=0)
    env.reset()
    with LiveViewer(env, port=0) as viewer:
        assert viewer.panel.viewer._http_sock.getsockname()[0] == "127.0.0.1"
        assert (viewer.model.geom_dataid == env.fields["geom_dataid"][0]).all()  # the shown world's own objects
    env.sim.pool.shutdown()
