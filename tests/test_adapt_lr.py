"""Learning rate that follows the KL of the PPO updates (tacfind/train/adapt_lr.py): the rule, the updates, a resume."""

import json
import math

import pytest
import torch
from hydra import compose, initialize_config_dir
from test_resume import REPO, SMALL, run

from tacfind.train.adapt_lr import LR_MIN, adapt_lr
from tacfind.train.stages import parse_stages
from tacfind.train.trainer import Trainer

LR = 3e-4  # the stage's rate in these tests
needs_assets = pytest.mark.skipif(not (REPO / "third_party" / "sharpa").is_dir(),
                                  reason="robot assets missing: run scripts/fetch_assets.py")


@pytest.mark.parametrize("lr, cut, kl, expected", [
    (LR, True, math.nan, LR / 1.5),        # cut short
    (1.2e-5, True, math.nan, LR_MIN),      # floor
    (1e-4, False, 0.009, 1.5e-4),          # complete, small KL
    (LR / 1.2, False, 0.0, LR),            # never above the stage's rate
    (1e-4, False, 0.015, 1e-4),            # between
    (1e-4, False, 0.05, 1e-4),             # target_kl reached only in the last epoch
    (1e-4, False, math.nan, 1e-4)])
def test_rule(lr, cut, kl, expected):
    assert adapt_lr(lr, 1.5, LR, cut, kl, 0.02) == pytest.approx(expected, rel=1e-12)


def updates(tmp_path, start_lr: float, n: int, *overrides) -> tuple[list[float], list[dict], torch.Tensor]:
    """n updates on one seeded rollout, from `start_lr`: the rate after each, the logs, the final parameters."""
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [*SMALL, f"runs_dir={tmp_path}", "optim.epochs=2", f"train.stages.collector.lr={LR}",
                                 *overrides])
    tr = Trainer(cfg, None)
    stage = parse_stages(cfg.train, tr.model, cfg.optim)[0]
    params = tr.model.set_trainable(stage.train)
    opt = torch.optim.Adam(params, lr=start_lr)
    tr.recompute = (True, False)
    tr.collect(stage, 0)
    rates, logs = [], []
    for _ in range(n):
        logs.append(tr.update(stage, opt, params))
        rates.append(opt.param_groups[0]["lr"])
    tr.close()
    return rates, logs, torch.cat([p.detach().flatten() for p in params])


@needs_assets
@pytest.mark.parametrize("limits, epochs", [(["ppo.max_kl=0"], 1), (["ppo.target_kl=-1"], 1),
                                            (["ppo.max_kl=0", "optim.batch_size.ppo=16", "optim.epochs=1"], 1)])
def test_an_update_cut_short_lowers_the_rate(tmp_path, limits, epochs):
    """Halted by max_kl, stopped by target_kl after epoch 1 of 2, halted by the check after the last step."""
    rates, logs, _ = updates(tmp_path, LR, 2, "ppo.lr_adapt=1.5", *limits)
    assert rates == pytest.approx([LR / 1.5, LR / 1.5**2]) and logs[0]["ppo/epochs"] == epochs
    assert [x["ppo/lr"] for x in logs] == pytest.approx([LR, LR / 1.5])  # the rate the update was made with


@needs_assets
def test_small_kl_raises_the_rate_up_to_the_stage_rate(tmp_path):
    rates, logs, _ = updates(tmp_path, LR / 2, 3, "ppo.lr_adapt=1.5", "ppo.target_kl=1e6")
    assert rates == pytest.approx([LR * 0.75, LR, LR]) and logs[0]["ppo/epochs"] == 2


@needs_assets
def test_target_kl_reached_in_the_last_epoch_changes_nothing(tmp_path):
    rates, logs, _ = updates(tmp_path, LR / 2, 1, "ppo.lr_adapt=1.5", "ppo.target_kl=-1", "optim.epochs=1")
    assert rates == [LR / 2] and logs[0]["ppo/epochs"] == 1


@needs_assets
def test_off_keeps_the_rate_and_on_changes_only_later_updates(tmp_path):
    off, logs, a = updates(tmp_path, LR, 1, "ppo.max_kl=1e6", "ppo.target_kl=-1")
    on, _, b = updates(tmp_path, LR, 1, "ppo.max_kl=1e6", "ppo.target_kl=-1", "ppo.lr_adapt=1.5")
    assert off == [LR] and logs[0]["ppo/lr"] == LR and on == pytest.approx([LR / 1.5])
    assert torch.equal(a, b)


@needs_assets
def test_resume_keeps_the_lowered_rate(tmp_path):
    base = [f"train.stages.collector.lr={LR}", "ppo.max_kl=0", "ppo.lr_adapt=1.5"]  # every update is halted
    run_dir, _, _ = run(tmp_path, "train.stages.collector.iters=2", *base)
    latest = run_dir / "ckpt" / "latest.pt"
    assert torch.load(latest, weights_only=False)["optim"]["param_groups"][0]["lr"] == pytest.approx(LR / 1.5**2)
    run(tmp_path, "train.stages.collector.iters=3", *base, f"resume={run_dir}")
    # a lower stage rate is the new upper limit; with the option off the resumed run keeps the saved rate
    run(tmp_path, "train.stages.collector.iters=4", *base, f"resume={run_dir}", "train.stages.collector.lr=5e-5")
    run(tmp_path, "train.stages.collector.iters=5", *base, f"resume={run_dir}", "ppo.lr_adapt=null")
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["ppo/lr"] for r in rows] == pytest.approx([LR, LR / 1.5, LR / 1.5**2, 5e-5, 5e-5 / 1.5], rel=1e-3)
