"""Actor-critic policy: (o_t, z_touch, z_diff, confidence) -> distribution of the 28-D joint-target action, value.

The critic may also see privileged simulator state (asymmetric actor-critic). A blind policy (`blind`, the collect
task's data collector) reads only (o_t, z_touch): proprioception and touch, nothing about a target. A teacher
(`actor_priv_dim` > 0, `policy=privileged`) also gives the actor privileged object state (where the objects are).
A sighted policy with `split_norm` normalises z_touch exactly as the blind one does, so a blind policy's weights load
into it with zero columns for z_diff and the confidence (`widen_blind`) and it then acts exactly as the blind policy.
A direct policy (`direct`, the "no matcher" ablation) reads the target's shape code z_target in place of z_diff and
the confidence, through its own LayerNorm (`norm_target`); it widens from a blind policy in the same way.
A scene-set policy (`scene_set`, v18) also reads the scene-relative statistics of the target (`scene_set.STATS`: how
well the touch fits the target compared with the other objects on the table), appended after the confidence.
A memory policy (`memory`, v19) also reads the spatial memory block (`envs/spatial_memory.py`: a table grid of where
the hand searched, what it felt and how confident the matcher was there), appended after those; it widens from a
blind policy with zero columns as well.
`actor_obs` false (ablation) removes o_t from the ACTOR's input only: the actor then acts from the touch code (and the
target inputs); the critic keeps o_t, as it is a training-time aid and may see more than the actor (as it sees `priv`).
The action distribution is a Gaussian, or with `bins` a categorical over ordered bins per dimension (`binned.py`, v45).
"""

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from tacfind.networks import mlp
from tacfind.networks.binned import Binned, gaussian_steps
from tacfind.envs.spatial_memory import width as memory_width
from tacfind.networks.scene_set import STATS


class ActorCritic(nn.Module):
    """Actor MLP -> Gaussian mean with a state-independent learned log-std, or bin scores; critic MLP -> value."""

    def __init__(self, obs_dim: int, act_dim: int, priv_dim: int, dim: int, hidden: Sequence[int] = (256, 256, 128),
                 init_log_std: float = 0.0, blind: bool = False, actor_priv_dim: int = 0,
                 reset_log_std: float | None = None, floor_log_std: float | None = None,
                 max_log_std: float | None = None, split_norm: bool = False, from_blind: bool = False, direct: bool = False, scene_set: bool = False, scene_temp: float = 1.0,
                 memory: dict | None = None, actor_obs: bool = True, bins: int | None = None):
        """Args:
            obs_dim: D_o. act_dim: action size. priv_dim: privileged state size (0 = none).
            dim: width of z_touch and z_diff. hidden: hidden widths of both MLPs. init_log_std: initial log std.
            blind: drop z_diff and the confidence from both inputs.
            actor_priv_dim: privileged object input of the actor (and so of the critic too); 0 = none.
            reset_log_std: log std set after loading `init_from` weights (applied by the trainer); None: keep.
            floor_log_std: lower bound put on the loaded log std (trainer; None: none): raises only small noise.
            max_log_std: upper bound on the log std, kept after loading and every optimiser step (trainer; None: none).
            split_norm: (sighted only) LayerNorm z_touch and z_diff separately (`norm`, `norm_diff`) instead of
                jointly, so the z_touch path equals the blind policy's.
            from_blind: `init_from` holds a blind policy: the trainer widens its weights (`widen_blind`).
            direct: (split_norm only) the target input is z_target (B, dim) instead of [z_diff, confidence].
            scene_set: (split_norm, not direct) also read the (B, 4) scene statistics `rel` after the confidence.
            scene_temp: softmax temperature of the statistic p_target (read by `TacFind.perceive`).
            memory: (split_norm, not direct) the spatial memory's config (`policy.memory`, its `grid` G sets the
                width 5 G^2 + 7 of the extra input `spatial`); None = no memory.
            actor_obs: the actor reads o_t (default); False: only the critic does (module docstring).
            bins: K >= 3: a categorical over K ordered bins per action dimension, whose noise follows from the state: no
                `log_std` parameter, no `max_log_std`; init_log_std sets the noise at zero scores. None: Gaussian.
        """
        super().__init__()
        self.priv_dim, self.blind, self.actor_priv_dim = priv_dim, blind, actor_priv_dim
        self.dim, self.obs_dim, self.split, self.direct = dim, obs_dim, split_norm and not blind, direct and not blind
        assert self.split or not self.direct, "a direct policy needs split_norm"
        self.scene_set, self.scene_temp = scene_set and self.split and not self.direct, scene_temp
        assert self.scene_set == scene_set, "a scene-set policy needs split_norm and no direct input"
        self.n_memory = memory_width(memory["grid"]) if memory is not None else 0
        assert not self.n_memory or (self.split and not self.direct), "a memory policy needs split_norm, not direct"
        self.n_target = 0 if blind else dim + (not self.direct) + len(STATS) * self.scene_set + self.n_memory
        # latents have no fixed scale, unlike the normalised o_t
        self.norm = nn.LayerNorm(dim if blind or self.split else 2 * dim)
        if self.direct:
            self.norm_target = nn.LayerNorm(dim)
        elif self.split:
            self.norm_diff = nn.LayerNorm(dim)
        in_dim = obs_dim + dim + self.n_target + actor_priv_dim
        self.skip = 0 if actor_obs else obs_dim  # leading o_t columns the actor does not read
        self.actor, self.critic = mlp(in_dim - self.skip, *hidden, act_dim * (bins - 1 if bins else 1)), \
            mlp(in_dim + priv_dim, *hidden, 1)
        self.critic_apart = False  # `ppo.critic_lr` (set by the trainer): the value loss trains the critic alone
        self.bins = bins
        if bins is None:
            self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))
        else:
            assert bins >= 3, "policy.bins needs at least 3 bins"
            self.register_buffer("base", gaussian_steps(bins, math.exp(init_log_std)))  # (K - 1,)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)  # near-zero initial actions

    def forward(self, obs: Tensor, z_touch: Tensor, z_diff: Tensor, conf: Tensor,
                priv: Tensor | None = None, apriv: Tensor | None = None,
                rel: Tensor | None = None, spatial: Tensor | None = None) -> tuple[Normal | Binned, Tensor]:
        """Args:
            obs: (B, D_o) current observation o_t. z_touch: (B, dim). z_diff: (B, dim) the target input: z_diff,
                or z_target for a direct policy. conf: (B,) confidence in [0, 1] (unused by a direct policy).
            priv: (B, priv_dim) privileged state, required when priv_dim > 0.
            apriv: (B, actor_priv_dim) the actor's privileged object input, required when actor_priv_dim > 0.
            rel: (B, 4) scene statistics (`scene_set.STATS`), required by a scene-set policy.
            spatial: (B, 5 G^2 + 7) spatial memory block (`SpatialMemory.view`), required by a memory policy.
        Returns:
            action distribution with (B, act_dim) mean, value (B,).
        """
        if self.blind:
            x = torch.cat([obs, self.norm(z_touch)], -1)
        elif self.direct:
            x = torch.cat([obs, self.norm(z_touch), self.norm_target(z_diff)], -1)
        elif self.split:
            x = torch.cat([obs, self.norm(z_touch), self.norm_diff(z_diff), conf[:, None]]
                          + [rel] * self.scene_set + [spatial] * bool(self.n_memory), -1)
        else:
            x = torch.cat([obs, self.norm(torch.cat([z_touch, z_diff], -1)), conf[:, None]], -1)
        if self.actor_priv_dim:
            x = torch.cat([x, apriv], -1)
        out = self.actor(x[:, self.skip:])  # (B, act_dim), or (B, act_dim * (K - 1)) scores of the steps between bins
        dist = Normal(out, self.log_std.exp().expand(x.shape[0], -1)) if self.bins is None else \
            Binned.from_steps(out.unflatten(-1, (-1, self.bins - 1)) + self.base)
        if self.priv_dim:
            x = torch.cat([x, priv], -1)
        return dist, self.critic(x.detach() if self.critic_apart else x).squeeze(-1)

    def widen_blind(self, state: dict[str, Tensor], prefix: str = "policy.") -> dict[str, Tensor]:
        """A blind policy's weights in this sighted `split_norm` policy's layout: zero columns for the target inputs
        (LN(z_diff), the confidence, the scene statistics and the memory block, or LN(z_target) when direct) in the
        first layer of actor
        and critic, the target input's LayerNorm from this policy. With them the policy computes exactly the blind
        policy's action distribution and value, whatever the target inputs are.

        Args:
            state: a state dict holding the blind policy under `prefix` (other keys pass through).
        Returns:
            the state dict with the policy entries replaced.
        """
        assert self.split, "widen_blind needs a sighted policy with split_norm"
        extra = self.n_target  # blind input: [o_t (not in the actor without `actor_obs`), LN(z_touch), apriv?]
        name = "norm_target" if self.direct else "norm_diff"
        out = dict(state)
        for net in ("actor", "critic"):
            cut = self.obs_dim + self.dim - (self.skip if net == "actor" else 0)
            w = state[f"{prefix}{net}.0.weight"]  # (hidden, in_blind)
            out[f"{prefix}{net}.0.weight"] = torch.cat([w[:, :cut], w.new_zeros(w.shape[0], extra), w[:, cut:]], 1)
        out |= {f"{prefix}{name}.{k}": v.detach().clone() for k, v in getattr(self, name).state_dict().items()}
        return out
