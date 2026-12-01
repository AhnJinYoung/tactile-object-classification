"""Frozen privileged teacher (the v5 policy) for the structured student's imitation loss (`structured_loss.py`).

Built from the teacher run's own resolved config (`config.yaml` next to its `ckpt/`), so the teacher network is
exactly the one that was trained; it reads the student's observation windows plus the privileged object input of the
SAME states the student visits (DAgger style) and returns its action mean in joint-target increments.
"""

from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch import Tensor

from tacfind.networks.model import TacFind
from tacfind.spec import EnvSpec


class Teacher:
    """Args: ckpt: checkpoint file (relative paths: from the repository root). spec: the student env's spec (o_t and
    the privileged object input must match the teacher's). device: torch device."""

    def __init__(self, ckpt: str | Path, spec: EnvSpec, device):
        path = Path(ckpt)
        path = path if path.is_absolute() else Path(__file__).resolve().parents[2] / path
        cfg = OmegaConf.load(path.parent.parent / "config.yaml")
        assert cfg.env.get("actor_priv"), f"{path}: not a privileged teacher"
        self.history = cfg.history
        self.model = TacFind(cfg, EnvSpec(obs_dim=spec.obs_dim, act_dim=spec.act_dim, priv_dim=spec.priv_dim,
                                          actor_priv_dim=spec.actor_priv_dim)).to(device).eval()
        self.model.load_state_dict(torch.load(path, map_location=device)["model"])
        self.model.requires_grad_(False)

    @torch.no_grad()
    def action(self, obs_hist: Tensor, hist_mask: Tensor, priv: Tensor, apriv: Tensor) -> Tensor:
        """Teacher action mean (B, 28) on observation windows (B, H, D_o) (the last `history` steps are used)."""
        h = self.history
        assert obs_hist.shape[1] >= h, "the student's history must cover the teacher's"
        z = self.model.touch_encoder(obs_hist[:, -h:], hist_mask[:, -h:])
        zero = torch.zeros_like(z)
        dist, _ = self.model.policy(obs_hist[:, -1], z, zero, zero[:, 0], priv, apriv)
        return dist.mean
