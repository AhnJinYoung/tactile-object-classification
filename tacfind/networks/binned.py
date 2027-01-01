"""Binned action distribution: every action dimension is a categorical over K ordered bins (`policy.bins`).

As in Tang & Agrawal (arXiv 1901.10500) and OpenAI's Dactyl (arXiv 1808.00177). `ActorCritic` returns a `Binned` in
place of a `Normal`; the trainer uses either through the same methods. Unlike a Gaussian it can have several peaks, and
its noise depends on the state. The bins keep their order: the actor scores the step from each bin to the next.
"""

import torch
from torch import Tensor


def centres(k: int, device=None) -> Tensor:
    """(K,) bin centres, equally spaced on [-1, 1], the range the env clamps actions to."""
    return torch.linspace(-1.0, 1.0, k, device=device)


def gaussian_steps(k: int, std: float) -> Tensor:
    """(K - 1,) log-probability differences between neighbouring bins of the discretised N(0, std^2)."""
    return -centres(k).square().diff() / (2 * std ** 2)


class Binned:
    """Independent categoricals over the bin centres, with the interface of `torch.distributions.Normal`.

    Args:
        logits: (B, act_dim, K) unnormalised log-probabilities.
    """

    def __init__(self, logits: Tensor):
        self.logp = logits.log_softmax(-1)  # (B, act_dim, K)
        self.x = centres(logits.shape[-1], logits.device)

    @classmethod
    def from_steps(cls, steps: Tensor) -> "Binned":
        """From the log-probability differences of neighbouring bins, (B, act_dim, K - 1)."""
        return cls(torch.nn.functional.pad(steps.cumsum(-1), (1, 0)))

    @property
    def probs(self) -> Tensor:
        """(B, act_dim, K) bin probabilities."""
        return self.logp.exp()

    @property
    def mean(self) -> Tensor:
        """(B, act_dim) expected action; between two peaks it can be an action the policy never takes."""
        return self.probs @ self.x

    @property
    def mode(self) -> Tensor:
        """(B, act_dim) centre of the most probable bin."""
        return self.x[self.logp.argmax(-1)]

    @property
    def stddev(self) -> Tensor:
        """(B, act_dim) standard deviation of the action."""
        return (self.probs * (self.x - self.mean[..., None]).square()).sum(-1).sqrt()

    @torch.no_grad()
    def sample(self) -> Tensor:
        """(B, act_dim) bin centres, drawn with the Gumbel-max trick."""
        gumbel = -torch.empty_like(self.logp).exponential_().log()
        return self.x[(self.logp + gumbel).argmax(-1)]

    def log_prob(self, action: Tensor) -> Tensor:
        """(B, act_dim) log-probability of the bins nearest to `action` (B, act_dim)."""
        k = len(self.x)
        idx = ((action + 1) / 2 * (k - 1)).round().long().clamp(0, k - 1)
        return self.logp.gather(-1, idx[..., None]).squeeze(-1)

    def entropy(self) -> Tensor:
        """(B, act_dim) entropy in nats, at most log K."""
        return -(self.probs * self.logp).sum(-1)
