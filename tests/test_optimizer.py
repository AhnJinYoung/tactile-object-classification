"""The critic apart from the rest (tacfind/train/optimizer.py, `ppo.critic_lr`): gradients, groups, rates, a resume."""

import json

import pytest
import torch
from hydra import compose, initialize_config_dir
from test_resume import REPO, SMALL, run

from tacfind.train.optimizer import make_optimizer
from tacfind.train.stages import parse_stages
from tacfind.train.trainer import Trainer

LR, CRITIC_LR = 1e-4, 3e-4
needs_assets = pytest.mark.skipif(not (REPO / "third_party" / "sharpa").is_dir(),
                                  reason="robot assets missing: run scripts/fetch_assets.py")


@pytest.fixture
def trained(tmp_path):
    """A small trainer with one rollout, its stage and its parameters."""
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [*SMALL, f"runs_dir={tmp_path}", "ppo.lr_adapt=1.5"])
    tr = Trainer(cfg, None)
    stage = parse_stages(cfg.train, tr.model, cfg.optim)[0]
    params = tr.model.set_trainable(stage.train)
    tr.recompute = (True, False)
    tr.collect(stage, 0)
    yield tr, stage, params
    tr.close()


def value_grads(tr, stage) -> dict[str, float]:
    """Gradient size of the value loss alone, for the critic and for everything else that trains."""
    t, n = torch.arange(tr.T).repeat_interleave(tr.N), torch.arange(tr.N).repeat(tr.T)
    tr.model.zero_grad()
    tr.losses(stage, t, n, torch.rand(len(t)), torch.rand(len(t)))[1]["loss/value"].backward()
    size = lambda critic: sum(p.grad.abs().sum().item() for k, p in tr.model.named_parameters()  # noqa: E731
                              if p.grad is not None and (".critic." in k) == critic)
    return {"critic": size(True), "rest": size(False)}


@needs_assets
def test_the_value_loss_trains_the_critic_alone(trained):
    tr, stage, params = trained
    make_optimizer(tr.model, params, LR, None)
    assert min(value_grads(tr, stage).values()) > 0
    make_optimizer(tr.model, params, LR, CRITIC_LR)
    assert value_grads(tr, stage)["rest"] == 0 < value_grads(tr, stage)["critic"]


@needs_assets
def test_groups_and_rates(trained):
    tr, stage, params = trained
    opt = make_optimizer(tr.model, params, LR, CRITIC_LR)
    critic = {id(p) for p in tr.model.policy.critic.parameters()}
    assert [{id(p) for p in g["params"]} == critic for g in opt.param_groups] == [False, True]
    assert sum(len(g["params"]) for g in opt.param_groups) == len(params)
    tr.cfg.ppo.max_kl = 0.0  # halted: the policy's rate falls, the critic's stays
    tr.update(stage, opt, params)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([LR / 1.5, CRITIC_LR])


@needs_assets
def test_resume_with_and_without_the_option(tmp_path):
    base = [f"train.stages.collector.lr={LR}", "ppo.max_kl=0", "ppo.lr_adapt=1.5"]  # every update is halted
    run_dir, _, _ = run(tmp_path, "train.stages.collector.iters=2", *base)
    groups = lambda: torch.load(run_dir / "ckpt" / "latest.pt", weights_only=False)["optim"]["param_groups"]  # noqa: E731
    assert len(groups()) == 1
    for iters in (3, 4):  # switched on: the saved rate, fresh averages; then a plain resume with two groups
        run(tmp_path, f"train.stages.collector.iters={iters}", *base, f"resume={run_dir}", f"ppo.critic_lr={CRITIC_LR}")
        assert [g["lr"] for g in groups()] == pytest.approx([LR / 1.5**iters, CRITIC_LR])
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["ppo/lr"] for r in rows] == pytest.approx([LR / 1.5**k for k in range(4)], rel=1e-3)
