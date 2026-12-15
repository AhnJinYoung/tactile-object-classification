"""`policy.actor_obs` (ablation: o_t only in the critic): the default is today's policy bit for bit, with the option off
the actor ignores o_t while the critic reads it, and a blind no-o_t policy widens into the sighted one exactly."""

import torch

from tacfind.networks.model import TacFind
from tacfind.networks.policy import ActorCritic
from tests.test_networks import SPEC, make_cfg, make_inputs


def policy(**kw) -> ActorCritic:
    torch.manual_seed(0)
    return ActorCritic(obs_dim=24, act_dim=28, priv_dim=5, dim=16, hidden=(32, 32), blind=True, **kw)


def test_default_is_unchanged():
    """Same seed, same parameters and outputs as a policy built without the option (the pre-option layout)."""
    a, b = policy(), policy(actor_obs=True)
    assert a.actor[0].weight.shape == (32, 24 + 16)
    obs, z, priv = torch.randn(3, 24), torch.randn(3, 16), torch.randn(3, 5)
    for x, y in zip(a.state_dict().values(), b.state_dict().values()):
        assert torch.equal(x, y)
    (da, va), (db, vb) = a(obs, z, None, None, priv), b(obs, z, None, None, priv)
    assert torch.equal(da.mean, db.mean) and torch.equal(va, vb)


def test_actor_ignores_obs_critic_reads_it():
    p = policy(actor_obs=False)
    with torch.no_grad():
        for v in p.parameters():
            v.add_(0.05 * torch.randn_like(v))
    assert p.actor[0].weight.shape == (32, 16) and p.critic[0].weight.shape == (32, 24 + 16 + 5)
    z, priv = torch.randn(3, 16), torch.randn(3, 5)
    d0, v0 = p(torch.randn(3, 24), z, None, None, priv)
    d1, v1 = p(torch.randn(3, 24), z, None, None, priv)
    assert torch.equal(d0.mean, d1.mean) and not torch.allclose(v0, v1)


def test_widened_blind_no_obs_policy_acts_as_the_blind_one():
    torch.manual_seed(0)
    blind_cfg, sighted_cfg = make_cfg(matcher="latent"), make_cfg(matcher="latent")
    blind_cfg.policy.blind, sighted_cfg.policy.split_norm = True, True
    blind_cfg.policy.actor_obs = sighted_cfg.policy.actor_obs = False
    blind, sighted = TacFind(blind_cfg, SPEC), TacFind(sighted_cfg, SPEC)
    with torch.no_grad():
        for v in blind.policy.parameters():
            v.add_(0.05 * torch.randn_like(v))
    sighted.load_state_dict(sighted.policy.widen_blind(blind.state_dict()))
    x, priv = make_inputs(4), torch.randn(4, SPEC.priv_dim)
    d0, v0, _ = blind(**x, priv=priv)
    d1, v1, p1 = sighted(**x, priv=priv)
    assert p1.z_diff.abs().sum() > 0
    assert torch.allclose(d0.mean, d1.mean, atol=1e-6) and torch.allclose(v0, v1, atol=1e-6)
