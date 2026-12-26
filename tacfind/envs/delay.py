"""Signals that arrive late: a short history of a batched signal from which every world reads its own delay.

Used by the pressure sensor (`taxels.py`) and the joint sensors and motor commands (`realism.py`)."""

import torch


class DelayLine:
    """The last `depth` + 1 values of a signal (N, F), newest first, on `device`."""

    def __init__(self, n: int, width: int, depth: int, device: torch.device):
        self.past = torch.zeros(n, depth + 1, width, device=device)

    def fill(self, mask: torch.Tensor, x: torch.Tensor) -> None:
        """Worlds in `mask` (N,) start a new episode: their whole history becomes x (N, F)."""
        self.past = torch.where(mask[:, None, None], x[:, None], self.past)

    def push(self, x: torch.Tensor, delay: torch.Tensor) -> torch.Tensor:
        """Append x (N, F), one control step later; returns the value of `delay` (N,) long steps ago, (N, F)."""
        self.past = torch.cat([x[:, None], self.past[:, :-1]], 1)
        return self.past[torch.arange(len(x), device=x.device), delay]


def draw_steps(limits: tuple[int, int], n: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    """(n,) long numbers of control steps, uniform from limits[0] to limits[1] inclusive."""
    return torch.randint(int(limits[0]), int(limits[1]) + 1, (n,), generator=gen, device=device)
