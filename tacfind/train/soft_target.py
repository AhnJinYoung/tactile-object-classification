"""Softness experiment in training: the target cloud with a per-point rigidity channel, the rigidity probe and the
checkpoint widening for new observation columns (e.g. `hand_tau` appended to `env.obs_groups`). Everything here is a
no-op unless the target encoder has an extra input (`target_encoder.in_extra: 1`), `rig_probe` is on, the
observation is wider than the checkpoint's, or the matcher has its own touch encoder (`perception_touch: own`).

Target rows: the library code (contrastive negatives, the confidence of other objects) uses each object's nominal
rigidity; the target of a sample uses the rigidity the simulation drew for its episode (obs "target_rig", stored with
the window), so its code changes with the felt softness. During rollouts a sighted actor reads the target code of each
world from `TargetCache`, re-encoded only for worlds whose episode just started.
"""

import torch
from torch import Tensor

from tacfind.networks.target_encoder import TargetCode


def library_clouds(env, in_extra: int) -> Tensor:
    """(S, P, 6 [+ 1]) clouds of the env's split objects, with their nominal per-point rigidity when `in_extra`."""
    clouds = env.clouds[env.lib_ids]
    if not in_extra:
        return clouds
    assert env.softness is not None, "a rigidity channel needs env.objects.softness"
    return torch.cat([clouds, env.softness.nominal_rig()[..., None]], -1)


def sample_clouds(env, target: Tensor, rig: Tensor) -> Tensor:
    """(B, P, 7) clouds of library objects `target` (B,) with the drawn per-point rigidity `rig` (B, P)."""
    return torch.cat([env.clouds[target], rig[..., None].to(env.clouds.dtype)], -1)


def store_fields(obs: dict, info: dict | None) -> dict[str, Tensor]:
    """Buffer fields of a step: target_rig (N, P) half, touch_rig (N,) = rigidity under the pad pressing hardest
    (-1: no object contact)."""
    if "target_rig" not in obs:
        return {}
    rig = obs["target_rig"].half()
    if info is None or "tip_rig" not in info:
        return {"target_rig": rig, "touch_rig": torch.full_like(obs["first"], -1.0, dtype=torch.float32)}
    tip, force = info["tip_rig"], obs["pts"][..., 6]  # (N, 5)
    pad = torch.where(tip >= 0, force, -1.0).argmax(1, keepdim=True)
    return {"target_rig": rig, "touch_rig": tip.gather(1, pad)[:, 0]}


class TargetCache:
    """Per-world target code for rollouts with a rigidity channel: re-encoded where an episode starts."""

    def __init__(self):
        self.code: TargetCode | None = None

    @torch.no_grad()
    def refresh(self, model, env, obs: dict, chunk: int) -> None:
        """Encode the worlds whose observation is an episode's first (all on the first call)."""
        idx = torch.arange(env.n, device=env.device) if self.code is None else obs["first"].nonzero()[:, 0]
        if not len(idx):
            return
        parts = [model.encode_target(sample_clouds(env, obs["target"][i], obs["target_rig"][i])) for i in
                 idx.split(chunk)]
        new = TargetCode(*(torch.cat([getattr(p, f) for p in parts]) for f in ("tokens", "pos", "z")))
        if self.code is None:
            self.code = new
        else:
            for f in ("tokens", "pos", "z"):
                getattr(self.code, f)[idx] = getattr(new, f)

    def __getitem__(self, idx: Tensor) -> TargetCode:
        return self.code[idx]


def rig_probe_terms(model, p, w: dict) -> dict[str, Tensor]:
    """Loss and metrics of the rigidity probe on the matcher's (detached) touch feature: MSE to the rigidity of the
    touched part, on windows that end in an object contact."""
    z = (p.z_match if p.z_match is not None else p.z_touch).detach()
    pred, y = model.rig_probe(z.float())[:, 0], w["touch_rig"].float()
    keep = y >= 0
    n = keep.sum().clamp(min=1)
    err = (pred - y) * keep
    var = (((y - (y * keep).sum() / n) * keep) ** 2).sum() / n
    mse = (err ** 2).sum() / n
    return {"loss/rig_probe": mse, "probe/rig_mae": err.abs().sum() / n, "probe/rig_r2": 1 - mse / var.clamp(min=1e-6)}


def widen_obs(state: dict, model) -> dict:
    """A checkpoint with fewer observation columns (read from its touch encoder's input layer) in this model's layout:
    the new columns, appended at the end of o_t, get zero weights (touch encoders' input layer; actor and critic first
    layers, where o_t comes first), so the networks start as the checkpoint's. The matcher's own touch encoder is
    copied from the actor's when the checkpoint has none."""
    new_dim, out = model.policy.obs_dim, dict(state)
    w_in = state.get("touch_encoder.embed.weight")
    old_dim = new_dim if w_in is None else w_in.shape[1]
    extra = new_dim - old_dim
    for key, w in state.items():
        if not extra or w.dim() != 2:
            continue
        if key.startswith("touch_encoder.") and w.shape[1] == old_dim:  # per-step embedding (cnn1d / transformer)
            out[key] = torch.cat([w, w.new_zeros(w.shape[0], extra)], 1)
        elif key in ("policy.actor.0.weight", "policy.critic.0.weight"):
            out[key] = torch.cat([w[:, :old_dim], w.new_zeros(w.shape[0], extra), w[:, old_dim:]], 1)
    if model.touch_encoder_m is not None and not any(k.startswith("touch_encoder_m.") for k in state):
        out |= {f"touch_encoder_m.{k[len('touch_encoder.'):]}": v.clone() for k, v in out.items()
                if k.startswith("touch_encoder.")}
    return out
