"""Structured blind actor-critic (`policy=structured`): touch memory, hand-terms actions, three gated phase heads and a
belief of where the nearest object is. Each part is a switch, so every ablation is one override.

Actor (blind; nothing privileged reaches it): trunk = MLP([o_t, LN(z_touch), memory feature]) -> h (B, F).
    memory     `MemoryEncoder` over the touch events and the cell grid (`envs/memory.py`)
    belief     head on h: nearest object's box centre (tcp frame, / 0.25 m) and half-extents (/ 0.1 m), mean and
               log-variance (6 + 6), and the logit of "an object is within reach"; trained by the auxiliary losses
               (`train/structured_loss.py`) on privileged labels; fed to the gate and the heads DETACHED, so PPO
               cannot bend what the belief means
    gate       three action heads (search, grasp, lift) on h + side inputs, mixed by a softmax gate over [h, side,
               memory fill, recent-touch share]; side = detached [belief mean, log-variance, P(reach), P(carried
               within H steps)] (the grasp-confidence head on h); off: one head
    task_space / synergy  the action u the Gaussian is over (`control/mapping.py`), mapped to joint increments
Shared learned log-std over u. Critic (privileged, asymmetric): MLP([o_t, LN(z_touch), s_priv, s_obj]); s_obj is the
privileged object input of the teacher (`envs/privileged.py`) and never reaches the actor.
`hand_frame` (env side) and `distill` (trainer side) are switches of this config read elsewhere.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from tacfind.control.mapping import ActionMap
from tacfind.networks import mlp
from tacfind.networks.memory_encoder import MemoryEncoder

PHASES = ("search", "grasp", "lift")
BELIEF_DIM = 13  # 6 mean + 6 log-variance + 1 reach logit


class StructuredPolicy(nn.Module):
    """See the module docstring.

    Args:
        obs_dim, act_dim, priv_dim, actor_priv_dim: sizes from the env spec (act_dim = 28 joint increments).
        dim: z_touch width. hidden: trunk / critic widths. init_log_std: initial log std of u.
        mem_spec: (K, event dim, grid shape) when the env keeps a touch memory, else None.
        memory, task_space, synergy, gate, belief: switches (module docstring). hand_frame, distill, aux (loss
            weights, `train/structured_loss.py`): read by the env / trainer.
        synergies, residual_scale, twist_step, rot_step, arm_step: `ActionMap` arguments. head_width: hidden width
            of each action / belief / confidence head.
    """

    def __init__(self, obs_dim: int, act_dim: int, priv_dim: int, dim: int, hidden: Sequence[int],
                 init_log_std: float, actor_priv_dim: int = 0, mem_spec: tuple | None = None, memory: bool = True,
                 task_space: bool = True, synergy: bool = True, gate: bool = True, belief: bool = True,
                 hand_frame: bool = True, distill: bool = True, synergies: dict | None = None,
                 residual_scale: float = 0.2, twist_step: float = 0.01, rot_step: float = 0.05,
                 arm_step: float = 0.03, head_width: int = 128, blind: bool = True, aux: dict | None = None):
        super().__init__()
        assert act_dim == 28 and blind, "the structured policy drives the 28 joint targets, blind"
        self.blind, self.priv_dim, self.actor_priv_dim = True, priv_dim, actor_priv_dim
        self.use_belief, self.use_gate = belief, gate
        self.map = ActionMap(task_space, synergy, dict(synergies or {}), residual_scale, twist_step, rot_step,
                             arm_step)
        self.memory = MemoryEncoder(mem_spec[1], mem_spec[2][0]) if memory and mem_spec else None
        self.norm = nn.LayerNorm(dim)
        width = hidden[0]
        self.trunk = nn.Sequential(mlp(obs_dim + dim + (self.memory.out_dim if self.memory else 0), width, width),
                                   nn.GELU())
        self.belief = mlp(width, head_width, BELIEF_DIM) if belief else None
        self.grasp = mlp(width, head_width, 1) if gate else None
        side = (BELIEF_DIM - 1 + 1) * belief + gate  # mean, log-var, P(reach); P(carried soon)
        self.heads = nn.ModuleList(mlp(width + side, head_width, self.map.dim) for _ in range(3 if gate else 1))
        self.gate = mlp(width + side + 2, 64, 3) if gate else None
        for head in self.heads:
            with torch.no_grad():
                head[-1].weight.mul_(0.01)  # near-zero initial actions
        self.log_std = nn.Parameter(torch.full((self.map.dim,), init_log_std))
        self.critic = mlp(obs_dim + dim + priv_dim + actor_priv_dim, *hidden, 1)

    def forward(self, obs: Tensor, z_touch: Tensor, z_diff: Tensor, conf: Tensor, priv: Tensor | None = None,
                apriv: Tensor | None = None, mem: Tensor | None = None, mem_valid: Tensor | None = None,
                grid: Tensor | None = None) -> tuple[Normal, Tensor, dict]:
        """Args:
            obs: (B, D_o). z_touch: (B, dim). z_diff, conf: unused (no target). priv: (B, P) and apriv: (B, P_a)
            privileged, critic only. mem: (B, K, 13), mem_valid: (B, K), grid: (B, C, H, W) touch memory.
        Returns:
            distribution over u (B, map.dim), value (B,), aux: "belief" (B, 13) or None, "grasp_logit" (B,) or
            None, "gate" (B, 3) or None, "mean" (B, map.dim).
        """
        z = self.norm(z_touch)
        x = [obs, z]
        if self.memory:
            x.append(self.memory(mem, mem_valid, grid))
        h = self.trunk(torch.cat(x, -1))
        belief = self.belief(h) if self.belief else None
        grasp = self.grasp(h)[:, 0] if self.grasp else None
        side = []
        if belief is not None:
            b = belief.detach()
            side += [b[:, :6], b[:, 6:12].clamp(-6, 4), torch.sigmoid(b[:, 12:])]
        if grasp is not None:
            side.append(torch.sigmoid(grasp.detach())[:, None])
        hs = torch.cat([h, *side], -1)
        means = torch.stack([head(hs) for head in self.heads], 1)  # (B, n_heads, dim)
        gate = None
        if self.gate:
            fill = mem_valid.float().mean(1, keepdim=True) if mem_valid is not None else h[:, :1] * 0
            recent = ((mem[..., -1] < 0.02) & mem_valid).float().mean(1, keepdim=True) if mem is not None else fill
            gate = torch.softmax(self.gate(torch.cat([hs, fill, recent], -1)), -1)
            mean = (gate[..., None] * means).sum(1)
        else:
            mean = means[:, 0]
        dist = Normal(mean, self.log_std.exp().expand_as(mean))
        c = [obs, z] + [t for t in (priv, apriv) if t is not None and t.shape[-1]]
        value = self.critic(torch.cat(c, -1)).squeeze(-1)
        return dist, value, {"belief": belief, "grasp_logit": grasp, "gate": gate, "mean": mean}

    def env_action(self, u: Tensor, jinv: Tensor | None) -> Tensor:
        """Joint-target increments (B, 28) of policy actions u (B, map.dim) (`ActionMap`, differentiable)."""
        return self.map(u, jinv)
