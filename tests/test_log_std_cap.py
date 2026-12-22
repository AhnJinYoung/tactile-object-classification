"""The action-noise cap `policy.max_log_std` (Trainer.cap_log_std): the from-scratch collector presets set it after
v24e's noise runaway, earlier presets leave it off, and the clamp holds after an optimiser step that pushes it up.
"""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from tacfind.networks.policy import ActorCritic
from tacfind.report.configs import compose_preset
from tacfind.train.trainer import Trainer

CAPPED = ("blind_pinch_lift_ycb_scratch", "blind_pinch_lift_ycb_scratch_large", "blind_pinch_lift_gso_scratch",
          "blind_pinch_lift_gso_scratch_noobs", "blind_firm_grip_ycb_scratch")  # v32, v29, v24d, v24e, v35


@pytest.mark.parametrize("preset", CAPPED + ("E001_baseline",))
def test_presets_set_the_cap(preset):
    policy = compose_preset(preset)[0]["policy"]
    assert policy.get("max_log_std") == (-1.0 if preset in CAPPED else None)


@pytest.mark.parametrize("cap", [-1.0, None])
def test_clamp_holds_after_a_step(cap):
    policy = ActorCritic(obs_dim=4, act_dim=3, priv_dim=0, dim=2, hidden=(8,), init_log_std=-1.0, max_log_std=cap)
    tr = SimpleNamespace(cfg=OmegaConf.create({"policy": {"max_log_std": cap}}), model=SimpleNamespace(policy=policy))
    opt = torch.optim.Adam([policy.log_std], lr=0.5)
    (-policy.log_std.sum()).backward()  # pushes the noise up, like the entropy bonus
    opt.step()
    Trainer.cap_log_std(tr)
    if cap is None:
        assert (policy.log_std > -1.0).all()
    else:
        assert torch.equal(policy.log_std.detach(), torch.full((3,), cap))
