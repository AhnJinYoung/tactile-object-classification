"""Exploration noise correlated in time (tacfind/train/noise.py): its statistics, the v44 preset, the trainer's actions.
`test_env_*` builds a trainer (server)."""

import pytest
import torch
from test_after_touch import preset, small

from tacfind.train.noise import LENGTH, ColoredNoise

N, DIM = 600, 20  # more sequences than one inverse FFT makes


def sequences(beta: float) -> torch.Tensor:
    """(LENGTH, N, DIM) one full set of sequences, read step by step."""
    torch.manual_seed(0)
    noise, idx, steps = ColoredNoise(N, DIM, beta, "cpu"), torch.arange(N), []
    for _ in range(LENGTH):
        steps.append(noise[idx])
        noise.advance()
    return torch.stack(steps)


@pytest.mark.parametrize("beta, lag1", [(0.5, (0.25, 0.5)), (1.0, (0.6, 0.9))])
def test_statistics(beta, lag1):
    x = sequences(beta)
    var = x.flatten(1).var(1)  # per step, over worlds and dimensions
    assert var.mean() == pytest.approx(1.0, abs=0.02) and (var - 1).abs().max() < 0.08
    assert x.flatten(1).mean(1).abs().max() < 0.05
    assert (x.abs() < 1).float().mean() == pytest.approx(0.6827, abs=0.01)  # Gaussian
    assert lag1[0] < (x[1:] * x[:-1]).mean() < lag1[1]
    power = torch.fft.rfft(x, dim=0).abs().square().mean((1, 2))[1:-1]
    f = torch.arange(1, len(power) + 1).float().log()
    slope = ((f - f.mean()) * power.log()).sum() / (f - f.mean()).square().sum()
    assert slope == pytest.approx(-beta, abs=0.03)


def test_worlds_and_dimensions_are_independent():
    x = sequences(0.5)
    for a, b in ((x[:, 1:], x[:, :-1]), (x[..., 1:], x[..., :-1]), (x[:, N // 2:], x[:, :N // 2])):
        assert (a * b).mean().abs() < 0.01


def test_new_sequences_when_used_up():
    noise, idx = ColoredNoise(3, 2, 0.5, "cpu"), torch.tensor([2, 0])
    old = noise.seq.clone()
    for _ in range(LENGTH - 1):
        noise.advance()
    assert torch.equal(noise[idx], old[-1, idx].float()) and noise[idx].shape == (2, 2)
    noise.advance()
    assert torch.equal(noise[idx], noise.seq[0, idx].float()) and not torch.equal(noise.seq, old)


def test_v44_is_v42_but_for_the_noise():
    old, new = preset("blind_feel_then_grip_ycb"), preset("blind_smooth_noise_ycb")
    assert old.action_noise_beta == 0 and new.version == "v44"
    for key in ("name", "version", "description", "action_noise_beta"):
        assert old[key] != new[key]
        old[key] = new[key]
    assert old == new


def test_env_actions_are_mean_plus_noise(cfg, tmp_path):
    """The stored actions of a rollout are mean + std * noise, their log-probabilities the Normal's."""
    from tacfind.train.stages import parse_stages
    from tacfind.train.trainer import Trainer
    tr = Trainer(small(tmp_path, "blind_smooth_noise_ycb"), None, training=True)
    first = tr.noise.step + 1  # `_act_all` advances before it acts
    tr.collect(parse_stages(tr.cfg.train, tr.model, tr.cfg.optim)[0], 0)
    eps = tr.noise.seq[first:first + tr.T].float()  # (T, N, act_dim)
    tr.deterministic, std = True, tr.model.policy.log_std.detach().exp()
    with torch.no_grad():
        mean = torch.stack([tr._act_all(t, None)["action"] for t in range(tr.T)])
    logp = torch.distributions.Normal(mean, std).log_prob(mean + std * eps).sum(-1)
    assert torch.allclose(tr.buf.step["action"], mean + std * eps, atol=1e-5)
    assert torch.allclose(tr.buf.step["logp"], logp, atol=1e-3)
    tr.close()
