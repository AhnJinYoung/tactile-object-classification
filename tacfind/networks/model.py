"""TacFind: the single aggregate that wires the four network modules together.

touch_encoder(obs_hist) -> z_touch; target_encoder(cloud) -> TargetCode; matcher(z_touch, touch_pts, TargetCode)
-> z_diff, confidence, e_touch; policy(o_t, z_touch, z_diff, confidence) -> (action distribution, value). A direct
policy (`policy=direct`) gets the target's shape code z_target in place of (z_diff, confidence). A scene-set policy
(`policy=scene_set`) also gets the target's scene-relative statistics: the matcher's confidence head is run on the same
touch against every other object on the table (`scene_set.py`). A memory policy (`policy=memory`) also gets the
spatial memory block (`envs/spatial_memory.py`), kept by the trainer and passed in `extra`.
Softness experiment (both off by default): `perception_touch: own` gives the matcher its own touch encoder (same
class, initialised from the actor's, trainable while the actor's stays frozen), so perception can learn to read
proprioception such as joint torque; `rig_probe: true` adds a linear probe that regresses the touched part's rigidity
from the matcher's touch feature (detached: a diagnostic, it never trains the networks).
Each module is built by Hydra from its config group, so swapping an architecture is a config change.
"""

from dataclasses import dataclass

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.distributions import Normal

from tacfind.networks.scene_set import Candidates, candidate_logits, scene_stats
from tacfind.networks.target_encoder import TargetCode
from tacfind.spec import EnvSpec


@dataclass
class Percept:
    """What the robot currently believes about the touched object.

    Attributes:
        z_touch: (B, dim) spatial-temporal touch embedding.
        z_diff: (B, dim) pooled difference between target and touch evidence.
        conf_logit: (B,) logit of "the touched object is the target".
        e_touch: (B, dim) contrastive embedding of the touched object.
        est_points: (B, K, 3) estimated contact points (m, centred) or None (only `matcher=latent_head`).
        z_target: (B, dim) the target's shape code (TargetCode.z), or None (no target given).
        rel: (B, 4) scene statistics of the target (`scene_set.STATS`), or None (not a scene-set policy).
        cand_logit: (B, S) confidence logit per scene slot (-inf: empty or the target), or None (as rel).
        z_match: (B, dim) the touch feature the matcher read (z_touch, or the perception encoder's), or None.
    """

    z_touch: Tensor
    z_diff: Tensor
    conf_logit: Tensor
    e_touch: Tensor
    est_points: Tensor | None = None
    z_target: Tensor | None = None
    rel: Tensor | None = None
    cand_logit: Tensor | None = None
    z_match: Tensor | None = None

    @property
    def conf(self) -> Tensor:
        """(B,) confidence in [0, 1]."""
        return torch.sigmoid(self.conf_logit)


class TacFind(nn.Module):
    """Touch encoder + target encoder + cross-modal matcher + actor-critic."""

    def __init__(self, cfg: DictConfig, spec: EnvSpec):
        """Args: cfg: root config (groups touch_encoder, target_encoder, matcher, policy; key history). spec: sizes."""
        super().__init__()
        self.touch_encoder = instantiate(cfg.touch_encoder, obs_dim=spec.obs_dim, history=cfg.history)
        self.target_encoder = instantiate(cfg.target_encoder)
        self.matcher = instantiate(cfg.matcher)
        mem = {"mem_spec": (spec.mem_k, spec.mem_dim, spec.grid_shape)} if spec.mem_k else {}  # structured policy
        self.policy = instantiate(cfg.policy, obs_dim=spec.obs_dim, act_dim=spec.act_dim, priv_dim=spec.priv_dim,
                                  actor_priv_dim=spec.actor_priv_dim, **mem)
        own = cfg.get("perception_touch", "shared") == "own"
        self.touch_encoder_m = instantiate(cfg.touch_encoder, obs_dim=spec.obs_dim, history=cfg.history) if own \
            else None  # the matcher's own touch encoder
        self.rig_probe = nn.Linear(cfg.dim, 1) if cfg.get("rig_probe") else None  # touched rigidity, diagnostic
        self.trainable: list[str] | None = None  # set by `set_trainable`; None = everything trains

    def touch_match(self, obs_hist: Tensor, hist_mask: Tensor, z_touch: Tensor) -> Tensor:
        """(B, dim) the touch feature the matcher reads: z_touch, or its own encoder's (`perception_touch: own`)."""
        return z_touch if self.touch_encoder_m is None else self.touch_encoder_m(obs_hist, hist_mask)

    def encode_target(self, cloud: Tensor) -> TargetCode:
        """Args: cloud (B, N, 6) = [xyz object frame (m), unit normal]. Returns: TargetCode."""
        return self.target_encoder(cloud)

    @property
    def blind(self) -> bool:
        """The policy sees no target (`policy=blind`): it gets zeros for z_diff and the confidence."""
        return self.policy.blind

    @property
    def direct(self) -> bool:
        """The policy reads the target's shape code z_target, not the matcher's outputs (`policy=direct`)."""
        return getattr(self.policy, "direct", False)

    @property
    def scene_set(self) -> bool:
        """The policy also reads the target's scene-relative statistics (`policy=scene_set`)."""
        return getattr(self.policy, "scene_set", False)

    @property
    def spatial(self) -> bool:
        """The policy also reads the spatial memory block (`policy=memory`)."""
        return bool(getattr(self.policy, "n_memory", 0))

    def perceive(self, obs_hist: Tensor, hist_mask: Tensor, touch_pts: Tensor, touch_mask: Tensor,
                 target: TargetCode | None, cand: Candidates | None = None) -> Percept:
        """Args:
            obs_hist: (B, H, D_o) oldest first. hist_mask: (B, H) bool, True = real step.
            touch_pts: (B, L, 8) contact points. touch_mask: (B, L) bool. target: TargetCode with B rows, or None
            (only when `blind`): the matcher is skipped and z_diff, confidence are zeros. A blind policy given a
            target gets the matcher's outputs for logging only (`act` hides them from it).
            cand: the scene's candidates (required by, and only used for, a scene-set policy).
        """
        z_touch = self.touch_encoder(obs_hist, hist_mask)
        if target is None:
            assert self.blind, "a sighted policy needs the target"
            zero = torch.zeros_like(z_touch)
            return Percept(z_touch, zero, zero[:, 0], zero)
        z_m = self.touch_match(obs_hist, hist_mask, z_touch)
        if not self.scene_set:
            return Percept(z_touch, **self.matcher(z_m, touch_pts, touch_mask, target), z_target=target.z, z_match=z_m)
        assert cand is not None, "a scene-set policy needs the scene's candidates"
        m = self.matcher  # its two stages by hand: the touch tokens are shared by the target and the candidates
        tokens, mask, e_touch, est_points = m.embed(z_m, touch_pts, touch_mask)
        z_diff, conf_logit = m.confidence(target, tokens, mask)
        cand_logit = candidate_logits(m.confidence, tokens, mask, cand)
        rel = scene_stats(conf_logit, cand_logit, e_touch, cand, self.policy.scene_temp)
        return Percept(z_touch, z_diff, conf_logit, e_touch, est_points, target.z, rel, cand_logit)

    def act(self, obs_hist: Tensor, percept: Percept, priv: Tensor | None = None, detach_matcher: bool = True,
            apriv: Tensor | None = None, extra: dict | None = None) -> tuple[Normal, Tensor, dict]:
        """Policy on o_t = obs_hist[:, -1].

        Args:
            detach_matcher: stop policy-loss gradients into z_diff / confidence (z_touch keeps its gradient path).
                A direct policy's z_target and a scene-set policy's statistics are always detached.
            apriv: (B, actor_priv_dim) the teacher actor's privileged object input (None: not a teacher).
            extra: further policy inputs (structured policy: mem, mem_valid, grid; memory policy: spatial (B, D),
                always detached).
        Returns:
            action distribution (mean (B, act_dim)), value (B,), the policy's auxiliary outputs ({} if none).
        """
        z_diff, conf = percept.z_diff, percept.conf
        if self.blind:  # the blind policy never sees the matcher's outputs, even when they were computed (logging)
            z_diff, conf = torch.zeros_like(z_diff), torch.zeros_like(conf)
        elif self.direct:  # the shape code takes the matcher's place; the matcher still runs, for logging only
            z_diff, conf = percept.z_target.detach(), torch.zeros_like(conf)
        elif detach_matcher:
            z_diff, conf = z_diff.detach(), conf.detach()
        if self.scene_set:  # the statistics never pass gradients back (like the matcher's outputs by default)
            extra = (extra or {}) | {"rel": percept.rel.detach()}
        if self.spatial:  # the memory never passes gradients back: it is built from detached signals
            extra = extra | {"spatial": extra["spatial"].detach()}
        out = self.policy(obs_hist[:, -1], percept.z_touch, z_diff, conf, priv, apriv, **(extra or {}))
        return out if len(out) == 3 else (*out, {})

    def forward(self, obs_hist: Tensor, hist_mask: Tensor, touch_pts: Tensor, touch_mask: Tensor, cloud: Tensor,
                priv: Tensor | None = None, detach_matcher: bool = True, apriv: Tensor | None = None,
                extra: dict | None = None, cand: Candidates | None = None) -> tuple[Normal, Tensor, Percept]:
        """encode_target + perceive + act in one call (cand: a scene-set policy's candidates).

        Returns: (dist, value (B,), Percept).
        """
        percept = self.perceive(obs_hist, hist_mask, touch_pts, touch_mask, self.encode_target(cloud), cand)
        return *self.act(obs_hist, percept, priv, detach_matcher, apriv, extra)[:2], percept

    def set_trainable(self, names: list[str]) -> list[nn.Parameter]:
        """Train only the named sub-modules (dotted paths, e.g. "matcher.embed"); freeze the rest in eval mode.

        The choice persists: a later `model.train()` keeps the frozen parts in eval mode.
        Returns:
            the trainable parameters, for the optimiser.
        """
        self.trainable = list(names)
        self.requires_grad_(False)
        for name in names:
            self.get_submodule(name).requires_grad_(True)
        self.train(self.training)
        return [p for p in self.parameters() if p.requires_grad]

    def train(self, mode: bool = True) -> "TacFind":
        """nn.Module.train, except that parts frozen by `set_trainable` stay in eval mode."""
        super().train(mode)
        if mode and self.trainable is not None:
            for module in self.children():
                module.train(False)
            for name in self.trainable:
                self.get_submodule(name).train()
        return self

    def param_counts(self) -> dict[str, int]:
        """Parameters per module (and per matcher stage), plus the total."""
        modules = dict(self.named_children(), **{"matcher.embed": self.matcher.embed,
                                                 "matcher.confidence": self.matcher.confidence})
        counts = {name: sum(p.numel() for p in m.parameters()) for name, m in modules.items()}
        return counts | {"total": sum(p.numel() for p in self.parameters())}
