"""Binned action distribution (tacfind/networks/binned.py): its statistics, the binned actor-critic, its presets, the
trainer's use of it. `test_env_*` builds a trainer (server)."""

import math
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from test_after_touch import preset, small

from tacfind.networks.binned import Binned, centres
from tacfind.networks.policy import ActorCritic
from tacfind.train.trainer import Trainer

K = 11


def policy(**kw) -> ActorCritic:
    torch.manual_seed(0)
    return ActorCritic(obs_dim=6, act_dim=4, priv_dim=3, dim=5, hidden=(16, 8), init_log_std=-1.0, blind=True, bins=K,
                       **kw)


def act(pi: ActorCritic, n: int = 7):
    """The policy on n random inputs."""
    return pi(torch.randn(n, 6), torch.randn(n, 5), None, None, torch.randn(n, 3))


def random_dist(n: int = 5) -> Binned:
    torch.manual_seed(0)
    return Binned(3 * torch.randn(n, 4, K))


def test_fresh_policy_is_the_discretised_gaussian():
    pi = policy(max_log_std=-1.0)
    assert not hasattr(pi, "log_std") and pi.actor[-1].out_features == 4 * (K - 1)
    with torch.no_grad():
        pi.actor[-1].weight.zero_(), pi.actor[-1].bias.zero_()
    dist, value = act(pi)
    x, std = centres(K), math.exp(-1.0)
    p = torch.exp(-x.square() / (2 * std ** 2))
    p = p / p.sum()
    assert value.shape == (7,) and torch.allclose(dist.probs.sum(-1), torch.ones(7, 4))
    assert torch.allclose(dist.probs, p.expand(7, 4, K), atol=1e-6) and dist.mean.abs().max() < 1e-6
    assert torch.allclose(dist.stddev, (p * x.square()).sum().sqrt().expand(7, 4), rtol=0.05)
    assert torch.allclose(dist.stddev, torch.tensor(std), rtol=0.05)  # v42's noise


def test_raising_one_score_moves_the_mass_to_the_higher_bins():
    steps = torch.zeros(1, 1, K - 1)
    steps[..., 4] = 2.0
    p = Binned.from_steps(steps).probs[0, 0]
    assert torch.allclose(p[1:].log() - p[:-1].log(), steps[0, 0], atol=1e-5)


def test_sampling_frequencies():
    torch.manual_seed(0)
    one = Binned(torch.randn(1, 3, K))
    n = 200_000
    a = Binned(one.logp.expand(n, -1, -1)).sample()
    freq = (a[..., None] - one.x).abs().lt(1e-6).float().mean(0)
    assert a.shape == (n, 3) and torch.allclose(freq.sum(-1), torch.ones(3))
    assert torch.allclose(freq, one.probs[0], atol=5e-3)


def test_log_prob_and_entropy_are_the_categoricals():
    dist = random_dist()
    ref = torch.distributions.Categorical(logits=dist.logp)
    idx = ref.sample()
    assert torch.allclose(dist.log_prob(dist.x[idx]), ref.log_prob(idx))
    assert torch.allclose(dist.entropy(), ref.entropy(), atol=1e-6)


@pytest.mark.parametrize("k", [3, 11, 64])
def test_log_prob_of_stored_samples(k):
    dist = Binned(torch.randn(500, 4, k))
    a = torch.tensor(dist.sample().tolist(), dtype=torch.float32)
    lp = dist.log_prob(a)
    assert lp.isfinite().all() and torch.equal(dist.x[dist.x.sub(a[..., None]).abs().argmin(-1)], a)
    assert torch.equal(dist.log_prob(dist.x.expand(500, 4, k)[..., 0]), dist.logp[..., 0])


def test_two_peaks():
    steps = torch.full((1, 1, K - 1), -8.0)  # peaks at bins 2 and 8, the second a little higher
    steps[..., :2] = 8.0
    steps[..., 5:8] = 8.0
    steps[..., 7] += 0.5
    dist = Binned.from_steps(steps)
    p = dist.probs[0, 0]
    assert p[2] > 0.3 and p[8] > p[2] and p[5] < 1e-6
    assert dist.mode.item() == pytest.approx(0.6) and abs(dist.mean.item()) < 0.3


def test_gradients_and_cap():
    """The policy loss reaches the actor, the noise cap leaves a binned policy alone, log-std resets are refused."""
    pi = policy(max_log_std=-1.0)
    dist, value = act(pi)
    (dist.log_prob(dist.sample()).sum() + dist.entropy().sum() + value.sum()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in pi.parameters())
    tr = SimpleNamespace(cfg=OmegaConf.create({"policy": {"max_log_std": -1.0, "reset_log_std": -1.0}}), binned=True,
                         model=SimpleNamespace(policy=pi, load_state_dict=lambda state: None))
    Trainer.cap_log_std(tr)
    with pytest.raises(AssertionError, match="reset_log_std"):
        Trainer._init_weights(tr, {}, None)
    tr.cfg.action_noise_beta = 0.5
    with pytest.raises(AssertionError, match="action_noise_beta"):
        Trainer.new_noise(tr, 2)


@pytest.mark.parametrize("ref, name, version", [("blind_feel_then_grip_ycb", "blind_bins_ycb", "v45"),
                                                ("blind_g1_feel_then_grip_ycb", "blind_g1_bins_ycb", "v46")])
def test_binned_presets_change_only_the_bins(ref, name, version):
    """v45 is v42 and v46 is v43 (the G1) but for the bins."""
    old, new = preset(ref), preset(name)
    assert old.policy.bins is None and new.policy.bins == K and new.version == version
    for key in ("name", "version", "description", "policy.bins"):
        assert OmegaConf.select(old, key) != OmegaConf.select(new, key)
        OmegaConf.update(old, key, OmegaConf.select(new, key))
    assert old == new


def test_env_rollout_and_update(cfg, tmp_path):
    """Stored actions are bin centres, their log-probabilities those of the update's path; one update runs."""
    from tacfind.train.optimizer import make_optimizer
    from tacfind.train.stages import parse_stages
    tr = Trainer(small(tmp_path, "blind_bins_ycb"), None, training=True)
    stage = parse_stages(tr.cfg.train, tr.model, tr.cfg.optim)[0]
    params = tr.model.set_trainable(stage.train)
    opt = make_optimizer(tr.model, params, stage.lr, tr.cfg.ppo.get("critic_lr"))
    tr.collect(stage, 0)
    st = tr.buf.step
    assert (st["action"][..., None] - centres(K)).abs().min(-1).values.max() < 1e-6
    t, n = torch.arange(tr.T).repeat_interleave(tr.N), torch.arange(tr.N).repeat(tr.T)
    with torch.no_grad():
        w = tr.buf.window(t, n)
        p = tr.model.perceive(w["obs_hist"], w["hist_mask"], w["touch_pts"], w["touch_mask"], None)
        dist, value, _ = tr.model.act(w["obs_hist"], p, w["priv"], apriv=w["apriv"])
    assert torch.allclose(dist.log_prob(st["action"][t, n]).sum(-1), st["logp"][t, n], atol=1e-3)
    assert torch.allclose(value, st["value"][t, n], atol=1e-3)
    out = tr.update(stage, opt, params)
    assert all(math.isfinite(out[k]) for k in ("loss/policy", "ppo/kl", "ppo/entropy", "ppo/action_std"))
    assert all(v.isfinite().all() for v in tr.model.policy.parameters())
    tr.close()
