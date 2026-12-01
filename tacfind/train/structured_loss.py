"""Auxiliary losses and phase diagnostics of the structured policy (`networks/structured.py`), added to PPO.

All labels come from privileged state that only supervises (the actor never reads it): the teacher's object input
s_obj (`envs/privileged.py`: slot 0 = nearest object, last 18 values = palm / pad vectors to its box, / 0.1 m).
    belief    Gaussian NLL of the nearest object's box centre (tcp frame, / 0.25 m) and half-extents (/ 0.1 m), rows
              with an object on the table; BCE of "within reach" = hand (palm or a pad) closer than `reach_dist`
    grasp     BCE of P(an object is carried within the next `grasp_horizon` steps) (`rollout.future_flag`), rows
              whose future is known
    imitate   mean squared difference of the student's action mean, mapped to joint increments, and the frozen
              teacher's (clipped to the env range), on rows where the teacher is imitable blind: the hand is closer
              than `imitate_dist` to the nearest object or a pad touches an object; weight `weight` x
              max(0, 1 - progress / anneal), progress = finished fraction of the stage
Gradients: all three reach the trunk (and the touch and memory encoders); the belief and grasp outputs enter the
gate and the heads detached, the critic has its own MLP.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from tacfind.envs.privileged import ACTOR_PER_SLOT

SLOT = ACTOR_PER_SLOT


def hand_distance(apriv: Tensor) -> Tensor:
    """(B,) distance from the closest of palm and pads to the nearest object's box, m (inf when none)."""
    d = (apriv[:, -18:].view(-1, 6, 3) * 0.1).norm(dim=-1).amin(1)
    return torch.where(apriv[:, 0] > 0, d, torch.inf)


def touching(apriv: Tensor, n_slots: int) -> Tensor:
    """(B,) bool: some pad touches some object (slot pad-contact features)."""
    slots = apriv[:, :SLOT * n_slots].view(-1, n_slots, SLOT)
    return (slots[..., 13:15] > 0).any(-1).any(-1)


def belief_loss(belief: Tensor, apriv: Tensor, reach_dist: float) -> tuple[Tensor, dict]:
    """NLL + BCE of the belief head (B, 13) against s_obj (B, P_a)."""
    has = apriv[:, 0] > 0
    target = torch.cat([apriv[:, 1:4], apriv[:, 10:13]], -1)
    mu, logvar = belief[:, :6], belief[:, 6:12].clamp(-6, 4)
    nll = 0.5 * (logvar + (target - mu).square() / logvar.exp()).mean(-1)
    nll = torch.where(has, nll, 0.0).sum() / has.sum().clamp(min=1)
    reach = (hand_distance(apriv) < reach_dist).float()
    bce = F.binary_cross_entropy_with_logits(belief[:, 12], reach)
    err = ((target - mu).square().mean(-1).sqrt() * has).sum() / has.sum().clamp(min=1)
    return nll + bce, {"belief/nll": nll.detach(), "belief/reach_bce": bce.detach(), "belief/rmse": err.detach(),
                       "belief/std": (0.5 * logvar).exp().mean().detach(), "belief/reach_label": reach.mean()}


def grasp_loss(logit: Tensor, label: Tensor, known: Tensor) -> tuple[Tensor, dict]:
    """BCE of the grasp-confidence logit (B,) on rows with a known label; calibration terms (5-bin ECE)."""
    bce = F.binary_cross_entropy_with_logits(logit, label.float(), reduction="none")
    loss = torch.where(known, bce, 0.0).sum() / known.sum().clamp(min=1)
    p, y, k = torch.sigmoid(logit.detach()), label.float(), known.float()
    bins = (p * 5).long().clamp(max=4)
    gap = (torch.zeros(5, device=p.device).index_add_(0, bins, (p - y) * k)).abs()
    nk = k.sum().clamp(min=1)
    return loss, {"conf/grasp_pred": (p * k).sum() / nk, "conf/grasp_label": (y * k).sum() / nk,
                  "conf/grasp_brier": ((p - y).square() * k).sum() / nk, "conf/grasp_ece": gap.sum() / nk,
                  "conf/grasp_known": k.mean()}


def imitation_loss(student: Tensor, teacher: Tensor, active: Tensor) -> Tensor:
    """Masked mean squared joint-increment difference (B, 28) vs the clipped teacher; zero (attached) if none."""
    err = (student - teacher.clamp(-1, 1)).square().mean(-1)
    return torch.where(active, err, 0.0).sum() / active.sum().clamp(min=1)


def gate_terms(gate: Tensor | None) -> dict:
    """Mean gate weight per phase head."""
    if gate is None:
        return {}
    return {f"gate/w_{name}": gate[:, i].mean().detach() for i, name in enumerate(("search", "grasp", "lift"))}


def switch_rate(gates: Tensor, done: Tensor) -> Tensor:
    """Share of steps (within an episode) where the dominant phase head changes. gates (T, N, 3), done (T, N)."""
    top = gates.argmax(-1)
    same_ep = ~done[:-1]
    return ((top[1:] != top[:-1]) & same_ep).float().sum() / same_ep.float().sum().clamp(min=1)
