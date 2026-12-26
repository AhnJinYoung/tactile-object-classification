"""Hand code: a small latent model of human hand poses for the Sharpa Wave hand, q_hand = decode(z).

A plain MLP VAE over single poses (no history), trained by `build.py` on retargeted DexYCB poses. The policy steers the
fingers through the 10 numbers z instead of 22 free joints (idea: PULSE, arXiv 2310.04582, with a static pose decoder).
z is normalised: over the human poses each dimension has mean 0 and std 1, and the dimensions are uncorrelated and
sorted by how far they move the hand.
"""

from pathlib import Path

import torch
from torch import nn


def mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    """Two hidden layers."""
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, n_out))


class HandCode(nn.Module):
    """VAE 22 joint angles <-> `dim` latents. `raw_*` work on the network's own latents, `encode` / `decode` on the
    normalised z."""

    def __init__(self, lo: torch.Tensor, hi: torch.Tensor, names: list[str], dim: int = 10, hidden: int = 256):
        """lo, hi: (J,) joint limits, rad; names: the J joint names in order."""
        super().__init__()
        self.dim, self.hidden, self.names, self.provenance = dim, hidden, list(names), {}
        self.encoder, self.decoder = mlp(len(names), hidden, 2 * dim), mlp(dim, hidden, len(names))
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.float32).clone())
        self.register_buffer("hi", torch.as_tensor(hi, dtype=torch.float32).clone())
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("to_raw", torch.eye(dim))  # raw = mean + z @ to_raw
        self.register_buffer("to_z", torch.eye(dim))  # its inverse

    def raw_encode(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, J) rad -> mean and log variance of the raw latents, (N, dim) each."""
        return self.encoder(2 * (q - self.lo) / (self.hi - self.lo) - 1).chunk(2, -1)

    def raw_decode(self, raw: torch.Tensor) -> torch.Tensor:
        """(N, dim) raw latents -> (N, J) rad inside the joint limits (tanh with 5 % headroom, so that poses exactly at
        a limit are reachable)."""
        half = (self.hi - self.lo) / 2
        q = self.lo + half + 1.05 * half * torch.tanh(self.decoder(raw))
        return torch.minimum(torch.maximum(q, self.lo), self.hi)

    def encode(self, q: torch.Tensor) -> torch.Tensor:
        """Joint angles (N, J), rad -> normalised latent means z (N, dim)."""
        return (self.raw_encode(q)[0] - self.mean) @ self.to_z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Normalised latents z (N, dim) -> joint angles (N, J), rad, inside the joint limits."""
        return self.raw_decode(self.mean + z @ self.to_raw)

    @torch.no_grad()
    def normalise(self, mean: torch.Tensor, to_raw: torch.Tensor) -> None:
        """Set the affine map raw = mean + z @ to_raw; mean (dim,), to_raw (dim, dim)."""
        self.mean.copy_(mean), self.to_raw.copy_(to_raw), self.to_z.copy_(torch.linalg.inv(to_raw))

    def save(self, path: str | Path) -> None:
        """Write weights, sizes, joint names (limits are buffers) and provenance."""
        torch.save({"sizes": {"dim": self.dim, "hidden": self.hidden}, "names": self.names,
                    "provenance": self.provenance, "state": {k: v.cpu() for k, v in self.state_dict().items()}}, path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "HandCode":
        """Frozen model in eval mode."""
        c = torch.load(path, map_location=device, weights_only=True)
        code = cls(c["state"]["lo"], c["state"]["hi"], c["names"], **c["sizes"])
        code.load_state_dict(c["state"])
        code.provenance = c["provenance"]
        return code.to(device).eval().requires_grad_(False)
