"""Perception metrics of stages 1-2 (logged, never optimised): retrieval of the touched object among the scene's objects
and among the whole library, the confidence's AUROC target vs. distractor touches, both by contact time, and the data
coverage of the collected windows (touch points per window, share of windows per object).

Called by `Trainer.losses` on every perception minibatch and by the zero-shot probe (`probe.py`); pure functions on
device tensors, no host sync.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

CONTACT_BINS = ((0.0, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, float("inf")))  # contact time in the episode, s


def auroc(score: Tensor, positive: Tensor, valid: Tensor) -> Tensor:
    """Area under the ROC curve (Mann-Whitney U; ties count half).

    Args:
        score: (B,) scores. positive: (B,) bool labels. valid: (B,) bool rows to use.
    Returns:
        scalar in [0, 1]; NaN when the valid rows lack positives or negatives.
    """
    pos, neg = valid & positive, valid & ~positive
    greater = (score[:, None] > score[None, :]).float() + 0.5 * (score[:, None] == score[None, :]).float()  # (B, B)
    pairs = pos[:, None] & neg[None, :]
    return (greater * pairs).sum() / pairs.sum()  # 0 / 0 = NaN


def scene_mask(scene: Tensor, lib_pos: Tensor, n_lib: int) -> Tensor:
    """(B, n_lib) bool: library entries that lie in each sample's scene.

    Args:
        scene: (B, K) long, library index of each scene object, -1 = empty slot. lib_pos: (n_all,) library index ->
            position in the split's library (-1 = other split). n_lib: split library size.
    """
    pos = torch.where(scene >= 0, lib_pos[scene.clamp(min=0)], -1)
    return torch.zeros(len(scene), n_lib + 1, dtype=torch.bool, device=scene.device).scatter_(
        1, torch.where(pos >= 0, pos, n_lib), True)[:, :n_lib]


def perception_metrics(e_touch: Tensor, z_lib: Tensor, label: Tensor, scene: Tensor, conf_logit: Tensor,
                       is_target: Tensor, contact_s: Tensor, n_points: Tensor) -> dict[str, Tensor]:
    """Retrieval and confidence metrics of one batch of windows.

    Args:
        e_touch: (B, dim) touch embeddings. z_lib: (n_lib, dim) library embeddings. label: (B,) long, library position
            of the touched object (-1 = no touch in the window). scene: (B, n_lib) bool, `scene_mask`.
        conf_logit: (B,) confidence logits. is_target: (B,) bool, the touched object is the episode's target.
        contact_s: (B,) contact time of the episode so far, s. n_points: (B,) valid touch points of the window.
    Returns:
        acc/top1_library, acc/top1_scene, acc/chance_scene (mean 1 / scene size), conf/auroc_target (target vs.
        distractor touches), data/touch_points (per touched window), per contact-time bin `ctime/top1_library_<bin>`
        and `ctime/auroc_<bin>`; scalars, NaN when a set is empty.
    """
    valid = label >= 0
    n_valid = valid.sum()
    sim = F.normalize(e_touch, dim=-1) @ F.normalize(z_lib, dim=-1).T  # (B, n_lib)
    hit_lib = sim.argmax(1) == label
    hit_scene = sim.masked_fill(~scene, -2.0).argmax(1) == label
    mean = lambda x, m: (x & m).sum() / m.sum()  # noqa: E731
    out = {"acc/top1_library": mean(hit_lib, valid), "acc/top1_scene": mean(hit_scene, valid),
           "acc/chance_scene": (valid / scene.sum(1).clamp(min=1)).sum() / n_valid,
           "conf/auroc_target": auroc(conf_logit, is_target, valid),
           "data/touch_points": (n_points * valid).sum() / n_valid}
    for lo, hi in CONTACT_BINS:
        name = f"{lo:g}-{hi:g}s".replace("-infs", "s+")
        m = valid & (contact_s >= lo) & (contact_s < hi)
        out |= {f"ctime/top1_library_{name}": mean(hit_lib, m), f"ctime/auroc_{name}": auroc(conf_logit, is_target, m)}
    return out


def object_share(label: Tensor, n_lib: int) -> Tensor:
    """(n_lib,) share of the touched windows (label >= 0) whose touched object is each library entry (0 if none)."""
    counts = torch.bincount(label[label >= 0], minlength=n_lib).float()
    return counts / counts.sum().clamp(min=1)
