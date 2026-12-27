"""The PPO step undo (tacfind/train/undo.py) and the bound on the critic's object positions: one extreme sample must not
move the policy for good."""

import copy
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from test_resume import REPO, SMALL

from tacfind.envs.bin_env import PRIV_MAX, PRIV_PER_SLOT, BinEnv
from tacfind.train.stages import parse_stages
from tacfind.train.trainer import Trainer
from tacfind.train.undo import Undo


def test_restore_takes_back_the_last_step_and_the_running_averages():
    p = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.Adam([p], lr=0.1)
    undo = Undo([p], opt)
    undo.restore()  # nothing kept yet
    for scale in (1.0, 1.0, 1e6):
        before, state = p.detach().clone(), copy.deepcopy(opt.state.get(p, {}))
        undo.keep()
        opt.zero_grad()
        (scale * p.sum()).backward()
        opt.step()
    undo.restore()
    assert torch.equal(p.detach(), before) and all(torch.equal(opt.state[p][k], v) for k, v in state.items())
    p.grad = None
    opt.zero_grad()
    p.sum().backward()
    opt.step()  # continues as if the bad step had never been
    assert torch.allclose(p.detach(), before - 0.1, atol=1e-5)


@pytest.mark.parametrize("max_kl, moves", [(0.0, False), (1e6, True)])
def test_an_update_beyond_max_kl_leaves_the_policy_as_it_was(tmp_path, max_kl, moves):
    if not (Path(REPO) / "third_party" / "sharpa").is_dir():
        pytest.skip("robot assets missing: run scripts/fetch_assets.py")
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [*SMALL, f"runs_dir={tmp_path}", f"ppo.max_kl={max_kl}",
                                 "optim.batch_size.ppo=16"])
    tr = Trainer(cfg, None)
    stage = parse_stages(cfg.train, tr.model, cfg.optim)[0]
    params = tr.model.set_trainable(stage.train)
    opt = torch.optim.Adam(params, lr=1e-3)
    tr.recompute = (True, False)
    tr.progress = 0.0
    tr.collect(stage, 0)
    before = [p.detach().clone() for p in params]
    out = tr.update(stage, opt, params)  # one minibatch: only the check after the last step can catch it
    same = all(torch.equal(a, p) for a, p in zip(before, params))
    assert out["ppo/halted"] == float(not moves) and same != moves
    tr.close()


def test_a_flung_object_gives_the_critic_a_bounded_position():
    if not (Path(REPO) / "third_party" / "sharpa").is_dir():
        pytest.skip("robot assets missing: run scripts/fetch_assets.py")
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", SMALL).env
    env = BinEnv(cfg, 2, history=10, device="cpu", seed=0)
    env.reset()
    body = env.obj_body[env.active[0, 0]]
    env.sim.xpos[0, body] += 1000.0
    priv = env._labels(env.reading)[0]["priv"].view(2, -1, PRIV_PER_SLOT)
    assert priv[0, 0, :3].tolist() == [PRIV_MAX] * 3 and priv[1].abs().max() < PRIV_MAX
    env.sim.pool.shutdown()
