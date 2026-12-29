"""Hand code actions (`env.hand.mode: code`): the policy steers the fingers through the latent hand model of
`tacfind/human/hand_code.py` (a VAE of human hand poses, q = decode(z)) plus a small correction per joint.

Sits between the policy's action and the hand targets of `BinEnv.step`. State per world: the code z (N, D) and the
correction c (N, 22) rad. Per control step, for a in [-1, 1]^(D + 22):
    z      += z_step a_z, clamped to +-z_max
    c       = (1 - corr_leak) c + corr_step a_c, clamped per joint to +-max(corr, |c| at the episode start)
    target -> decode(z) + c, at most `hand_step` rad per control step (the env then applies its limit and lead clamps)
`corr_touch` (null: off): in worlds that felt an object during the last `corr_window` s the limit of c is at least
`corr_touch`, so the fingers can open beyond the human poses around what they met; afterwards it falls back to the usual
one by at most `corr_step` per control step.
The wanted pose decode(z) + c stays within `lead` rad of the hand target in every joint, or a release would come late: a
step that would take it further ahead (than `lead`, or than it already is) is shortened, z and c by one factor per world.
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
        self.want = torch.zeros(n, len(lo), device=device)  # decode(z) + c, rad
        self.c, self.cap = torch.zeros(n, len(lo), device=device), torch.full((n, len(lo)), cfg.corr, device=device)
        self.wide = getattr(cfg, "corr_touch", None)  # rad
        self.usual = self.cap.clone()  # the limit without a recent contact, rad
        self.free = torch.zeros(n, dtype=torch.bool, device=device)  # worlds with the wide limit

    @torch.no_grad()
    def sync(self, mask: torch.Tensor, target: torch.Tensor) -> None:
        """Worlds in `mask` (N,): z and c that give the hand targets `target` (N, 22), rad, exactly."""
        target = target.float()  # the scripted explorer makes the env's targets float64
        z = self.code.encode(target).clamp(-self.cfg.z_max, self.cfg.z_max)
        c, m = target - self.code.decode(z), mask[:, None]
        self.z, self.c = torch.where(m, z, self.z), torch.where(m, c, self.c)
        self.want = torch.where(m, target, self.want)
        usual = c.abs().clamp(min=self.cfg.corr)
        self.cap, self.usual = torch.where(m, usual, self.cap), torch.where(m, usual, self.usual)

    @torch.no_grad()
    def __call__(self, action: torch.Tensor, target: torch.Tensor, free: torch.Tensor | None = None) -> torch.Tensor:
        """Apply `action` (N, D + 22) in [-1, 1]; `target` (N, 22) the previous hand targets, rad. Returns the new ones.
        free: (N,) bool, worlds with a recent object contact (needed with `corr_touch`)."""
        k, action = self.cfg, action.float()
        if self.wide is not None:
            self._move_cap(free)
        z = (self.z + k.z_step * action[:, :self.dim]).clamp(-k.z_max, k.z_max)
        c = (1 - k.corr_leak) * self.c + k.corr_step * action[:, self.dim:]
        c = torch.minimum(torch.maximum(c, -self.cap), self.cap)
        f = self._share(self.want - target.float(), self.code.decode(z) + c - self.want)
        self.z, self.c = self.z + f * (z - self.z), self.c + f * (c - self.c)
        self.want = self.code.decode(self.z) + self.c
        return target + (self.want - target).clamp(-self.step, self.step)

    def _move_cap(self, free: torch.Tensor) -> None:
        """Limit of c for this step: wide in the worlds `free` (N,), else back towards the usual one. It falls from |c|
        where that is larger (a shortened step left c behind): it never pulls c by more than `corr_step` at once."""
        self.free = free
        back = torch.maximum(torch.maximum(self.cap, self.c.abs()) - self.cfg.corr_step, self.usual)
        self.cap = torch.where(free[:, None], self.usual.clamp(min=self.wide), back)

    def _share(self, ahead: torch.Tensor, move: torch.Tensor) -> torch.Tensor:
        """(N, 1) share in [0, 1] of the step to take: the wanted pose, `ahead` (N, 22) rad of the target, moves by `move`;
        linear estimate of the largest share that keeps every joint within max(`lead`, the largest |ahead|)."""
        limit = ahead.abs().amax(1, keepdim=True).clamp(min=self.cfg.lead)
        room = (limit - ahead * move.sign()) / move.abs().clamp(min=1e-9)  # (N, 22) in units of `move`
        return room.amin(1, keepdim=True).clamp(0, 1)

    def obs(self) -> torch.Tensor:
        """Observation group `hand_code` (N, D): z / z_max."""
        return self.z / self.cfg.z_max

    def metrics(self) -> dict[str, torch.Tensor]:
        """Per world (N,): mean |c| (rad), whether any code dimension is at its limit, and with `corr_touch` whether the
        limit of c is the wide one."""
        wide = {} if self.wide is None else {"m/hand_free_frac": self.free.float()}
        return wide | {"m/hand_corr": self.c.abs().mean(1),
                       "m/hand_z_limit": (self.z.abs() >= self.cfg.z_max - 1e-6).any(1).float()}

    def save(self, run_dir: Path) -> None:
        """Copy the hand code file into a run directory (once), so the run can be used without `data/`."""
        if not (run_dir / FILE).exists():
            shutil.copyfile(self.path, run_dir / FILE)


def use_run_code(cfg: DictConfig, run_dir: Path) -> None:
    """Point `env.hand.code.path` of a run's config at the copy in its run directory (no copy: unchanged)."""
    if (run_dir / FILE).is_file():
        OmegaConf.update(cfg, "env.hand.code.path", str((run_dir / FILE).resolve()), force_add=True)
