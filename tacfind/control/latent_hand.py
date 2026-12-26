"""Hand code actions (`env.hand.mode: code`): the policy steers the fingers through the latent hand model of
`tacfind/human/hand_code.py` (a VAE of human hand poses, q = decode(z)) plus a small correction per joint.

Sits between the policy's action and the hand targets of `BinEnv.step`. State per world: the code z (N, D) and the
correction c (N, 22) rad. Per control step, for a in [-1, 1]^(D + 22):
    z      += z_step a_z, clamped to +-z_max
    c       = (1 - corr_leak) c + corr_step a_c, clamped per joint to +-max(corr, |c| at the episode start)
    target -> decode(z) + c, at most `hand_step` rad per control step (the env then applies its limit and lead clamps)
`sync` re-reads z and c from joint targets, so a start pose or a hand moved by joint increments (scripted explorer, viewer
sliders) is reproduced exactly: z = encode(target) clamped, c = the rest.
"""

import shutil
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parents[2]
FILE = "hand_code.pt"  # its copy in a run directory


class LatentHand:
    """z, c and the action map of every world.

    Args:
        cfg: `env.hand.code`. n: worlds N. lo, hi: (22,) joint limits, rad. step: `hand_step`, rad. device: env device.
    """

    def __init__(self, cfg, n: int, lo: torch.Tensor, hi: torch.Tensor, step: float, device):
        from tacfind.human.hand_code import HandCode
        self.path = REPO / cfg.path  # an absolute path stays as it is
        self.code, self.cfg, self.step = HandCode.load(self.path, device), cfg, step
        self.dim, self.n_act = self.code.dim, self.code.dim + len(lo)
        for mine, env in ((self.code.lo, lo), (self.code.hi, hi)):
            assert torch.allclose(mine, env, atol=1e-3), "the hand code was built for other joint limits / joint order"
        self.z = torch.zeros(n, self.dim, device=device)
        self.c, self.cap = torch.zeros(n, len(lo), device=device), torch.full((n, len(lo)), cfg.corr, device=device)

    @torch.no_grad()
    def sync(self, mask: torch.Tensor, target: torch.Tensor) -> None:
        """Worlds in `mask` (N,): z and c that give the hand targets `target` (N, 22), rad, exactly."""
        target = target.float()  # the scripted explorer makes the env's targets float64
        z = self.code.encode(target).clamp(-self.cfg.z_max, self.cfg.z_max)
        c, m = target - self.code.decode(z), mask[:, None]
        self.z, self.c = torch.where(m, z, self.z), torch.where(m, c, self.c)
        self.cap = torch.where(m, c.abs().clamp(min=self.cfg.corr), self.cap)

    @torch.no_grad()
    def __call__(self, action: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Apply `action` (N, D + 22) in [-1, 1]; `target` (N, 22) the previous hand targets, rad. Returns the new ones."""
        k, action = self.cfg, action.float()
        self.z = (self.z + k.z_step * action[:, :self.dim]).clamp(-k.z_max, k.z_max)
        c = (1 - k.corr_leak) * self.c + k.corr_step * action[:, self.dim:]
        self.c = torch.minimum(torch.maximum(c, -self.cap), self.cap)
        return target + (self.code.decode(self.z) + self.c - target).clamp(-self.step, self.step)

    def obs(self) -> torch.Tensor:
        """Observation group `hand_code` (N, D): z / z_max."""
        return self.z / self.cfg.z_max

    def metrics(self) -> dict[str, torch.Tensor]:
        """Per world (N,): mean |c| (rad), and whether any code dimension is at its limit."""
        return {"m/hand_corr": self.c.abs().mean(1),
                "m/hand_z_limit": (self.z.abs() >= self.cfg.z_max - 1e-6).any(1).float()}

    def save(self, run_dir: Path) -> None:
        """Copy the hand code file into a run directory (once), so the run can be used without `data/`."""
        if not (run_dir / FILE).exists():
            shutil.copyfile(self.path, run_dir / FILE)


def use_run_code(cfg: DictConfig, run_dir: Path) -> None:
    """Point `env.hand.code.path` of a run's config at the copy in its run directory (no copy: unchanged)."""
    if (run_dir / FILE).is_file():
        OmegaConf.update(cfg, "env.hand.code.path", str((run_dir / FILE).resolve()), force_add=True)
