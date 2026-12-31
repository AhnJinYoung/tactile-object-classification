"""Exploration noise that is correlated in time (Hollenstein et al. 2023, arXiv 2312.11091), for `Trainer._act`.

Every world and action dimension has its own sequence with power spectrum 1/f^beta, made with the inverse FFT (Timmer &
Koenig 1995). At any single step it is N(0, 1), so PPO's log-probabilities stay those of independent noise.
"""

import torch

LENGTH = 1000  # steps per sequence
CHUNK = 10_000  # sequences per inverse FFT: about 0.2 GB of temporary memory


class ColoredNoise:
    """Noise of `n` worlds, one shared step counter; `noise[idx]` reads the current step.

    Args:
        n: worlds. dim: action size. beta: spectral exponent (0 white, 1 pink). device: where the sequences live.
    """

    def __init__(self, n: int, dim: int, beta: float, device: torch.device | str):
        f = torch.fft.rfftfreq(LENGTH, device=device)
        f[0] = 1 / LENGTH
        scale = f ** (-beta / 2)
        re, im = scale.clone(), scale.clone()
        re[[0, -1]] *= 2**0.5  # frequency 0 and Nyquist are real: their variance sits in the real part
        im[[0, -1]] = 0.0
        # exact standard deviation of irfft's output, frequency 0 included, so that every step has variance 1
        std = (2 * (re.square() + im.square())[1:-1].sum() + re[0] ** 2 + re[-1] ** 2).sqrt() / LENGTH
        self.coef = torch.stack([re, im], -1) / std  # (LENGTH / 2 + 1, 2)
        self.seq = torch.empty(LENGTH, n, dim, dtype=torch.half, device=device)
        self._draw()

    def _draw(self) -> None:
        """New sequences for all worlds, in place."""
        self.step, dim = 0, self.seq.shape[-1]
        for part in self.seq.split(max(CHUNK // dim, 1), dim=1):  # views (LENGTH, worlds, dim)
            z = torch.randn(part.shape[1], dim, *self.coef.shape, device=self.seq.device) * self.coef
            part.copy_(torch.fft.irfft(torch.view_as_complex(z), n=LENGTH).permute(2, 0, 1))

    def advance(self) -> None:
        """Go to the next step; new sequences when these are used up."""
        self.step += 1
        if self.step == LENGTH:
            self._draw()

    def __getitem__(self, idx: torch.Tensor) -> torch.Tensor:
        """The current step's noise (len(idx), dim) of worlds `idx`."""
        return self.seq[self.step, idx].float()
