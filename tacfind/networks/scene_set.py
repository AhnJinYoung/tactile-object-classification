"""Scene candidate set of the v18 actor (`policy=scene_set`): how well the touch fits the target relative to the other
objects on the table.

The candidates are the target plus every other object in the world's scene, an unordered set without positions (a
target that is not on the table, in a target-absent scene, is still a candidate). The frozen matcher's confidence head
is run on the same touch tokens against every candidate's target tokens, batched over worlds x scene slots (one call,
no loop); the library's codes are encoded once per rollout, so a candidate is only a row gather. `scene_stats` reduces
the candidates' confidences to a fixed-size block for the actor, invariant to the order of the candidates.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from tacfind.networks.matcher import Confidence
from tacfind.networks.target_encoder import TargetCode

STATS = ("p_target", "margin", "max_other", "cos_margin")  # columns of `scene_stats`


@dataclass
class Candidates:
    """The scene's objects as candidates against one target per world.

    Attributes:
        code: TargetCode of the split library (L rows), encoded once.
        scene: (B, S) library row of the object in each scene slot, -1 = empty slot.
        target: (B,) library row of the target (on the table or not).
    """

    code: TargetCode
    scene: Tensor
    target: Tensor

    @property
    def others(self) -> Tensor:
        """(B, S) bool: the slot holds an object other than the target (the target's own slot is excluded)."""
        return (self.scene >= 0) & (self.scene != self.target[:, None])


def candidate_logits(head: Confidence, tokens: Tensor, mask: Tensor, cand: Candidates) -> Tensor:
    """The matcher's confidence logit of the same touch against each scene slot's object, in one batched call.

    Args:
        head: the matcher's confidence stage. tokens: (B, T, dim) touch tokens. mask: (B, T) bool.
        cand: the candidates.
    Returns:
        (B, S) logits; -inf where the slot is empty or holds the target (`Candidates.others`).
    """
    B, S = cand.scene.shape
    rows = cand.code[cand.scene.clamp(min=0).flatten()]  # (B * S) target codes, slot-major within a world
    touch = tokens[:, None].expand(B, S, *tokens.shape[1:]).flatten(0, 1)
    logit = head(rows, touch, mask[:, None].expand(B, S, -1).flatten(0, 1))[1].view(B, S)
    return logit.masked_fill(~cand.others, float("-inf"))


def scene_stats(conf_logit: Tensor, cand_logit: Tensor, e_touch: Tensor, cand: Candidates,
                temp: float = 1.0) -> Tensor:
    """Scene-relative statistics of the target (columns `STATS`).

    p_target: softmax over the candidates (target and others) of logit(b_k) / temp, at the target.
    margin: b_target - max over the other candidates of b_k. max_other: that maximum. cos_margin: the same margin on
    cos(e_touch, z_k). With no other candidate the maxima are 0, so margin = b_target, p_target = 1.

    Args:
        conf_logit: (B,) the target's confidence logit. cand_logit: (B, S) from `candidate_logits` (-inf = not a
            candidate). e_touch: (B, dim) touch embedding. cand: the candidates. temp: softmax temperature.
    Returns:
        (B, 4) float.
    """
    any_other = cand.others.any(1)
    zero = torch.zeros_like(conf_logit)
    logits = torch.cat([conf_logit[:, None], cand_logit], 1) / temp
    p_target = torch.softmax(logits, 1)[:, 0]
    max_other = torch.where(any_other, torch.sigmoid(cand_logit).amax(1), zero)  # sigmoid(-inf) = 0
    e = F.normalize(e_touch, dim=-1)
    cos = (e[:, None] * F.normalize(cand.code.z, dim=-1)[cand.scene.clamp(min=0)]).sum(-1)  # (B, S)
    cos_other = torch.where(any_other, cos.masked_fill(~cand.others, float("-inf")).amax(1), zero)
    cos_target = (e * F.normalize(cand.code.z[cand.target], dim=-1)).sum(-1)
    return torch.stack([p_target, torch.sigmoid(conf_logit) - max_other, max_other, cos_target - cos_other], 1)


def scene_top1(conf_logit: Tensor, cand_logit: Tensor, cand: Candidates) -> Tensor:
    """(B,) library row of the candidate with the highest confidence (the target wins ties)."""
    best = torch.cat([conf_logit[:, None], cand_logit], 1).argmax(1)
    slot = cand.scene.gather(1, (best - 1).clamp(min=0)[:, None])[:, 0]
    return torch.where(best == 0, cand.target, slot)
