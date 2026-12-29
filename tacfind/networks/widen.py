"""Weights of a policy with fewer observations for one with more (`init_widen`), used by `Trainer._init_weights`.

The new observation groups come last in o_t, so every layer that reads [o_t, ...] gets zero columns right after the old
o_t: the widened policy acts exactly like the old one until training moves these columns.
"""

import torch
from torch import Tensor


def widen_obs(state: dict[str, Tensor], obs_dim: int, actor_obs: bool = True) -> dict[str, Tensor]:
    """A `TacFind` state dict for a policy with `obs_dim` observations.

    Args:
        state: weights of the same networks trained on the first groups of o_t only. obs_dim: the new D_o.
        actor_obs: the actor reads o_t (False: its input has no such columns, `policy.actor_obs`).
    Returns:
        the state dict with zero columns inserted (`state` itself when the size is the same).
    """
    embed = "touch_encoder.embed.weight"
    assert embed in state, "init_widen needs a touch encoder that embeds o_t step by step (cnn1d, transformer)"
    old = state[embed].shape[1]
    assert old <= obs_dim, f"init_widen: the loaded policy has more observations ({old}) than this one ({obs_dim})"
    if old == obs_dim:
        return state
    out = dict(state)
    for name in (embed, "policy.critic.0.weight") + ("policy.actor.0.weight",) * actor_obs:
        w = state[name]
        out[name] = torch.cat([w[:, :old], w.new_zeros(len(w), obs_dim - old), w[:, old:]], 1)
    return out
