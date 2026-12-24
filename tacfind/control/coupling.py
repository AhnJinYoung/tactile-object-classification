"""Coupling of the four fingers (`env.hand.coupling`). claw: one jaw, applied to the env's 28 joint-target increments and
to the joint targets, so a v9-format policy (28 outputs) stays loadable.

    jaw      each finger flexion joint type (MCP flexion, PIP, DIP) of index, middle, ring and pinky receives the mean
             of the four fingers' commands, and their targets are re-synchronised to their mean after every update
             (and at reset), so no drift can open a scissor between adjacent fingers
    pinned   finger abduction (MCP_AA of the four fingers, target 0) and the pinky's palm joint (CMC, target
             `hand.pinky_cmc`) keep fixed targets; their commands are ignored
    thumb    all five thumb joints keep their own commands
soft (`project`): every finger keeps its own command, and the targets may leave the claw by a limited range: each flexion
joint +-r_flex around the four fingers' mean, each pinned joint +-r_spread around its fixed target. Range 0 is the claw.
The trainer opens the ranges over the run (`env.hand.free`); an episode's ranges are never below the deviations of the
hand pose it started with (`deviation`), so a three-finger start is not pulled back to the jaw.
Indices are in the env's action / target order (6 arm joints, then the 22 hand joints).
"""

import torch

ARM = 6
FLEX = ((5, 9, 13, 18), (7, 11, 15, 20), (8, 12, 16, 21))  # hand joints: MCP_FE, PIP, DIP of index..pinky
PINNED = (6, 10, 14, 17, 19)  # hand joints: MCP_AA of index..ring, pinky CMC, pinky MCP_AA
_FLEX = torch.tensor(FLEX) + ARM
_PINNED = torch.tensor(PINNED) + ARM


def couple(x: torch.Tensor, pinned: torch.Tensor | float | None = None) -> torch.Tensor:
    """Claw coupling of (N, 28) commands or targets: the four fingers' flexion joints of each type set to their mean;
    the pinned joints set to `pinned` ((5,) per `PINNED` joint, or one value; None: zero, for increments)."""
    flex, pin = _FLEX.to(x.device), _PINNED.to(x.device)
    out = x.clone()
    out[:, flex] = x[:, flex].mean(-1, keepdim=True).expand(-1, -1, flex.shape[1])
    out[:, pin] = 0.0 if pinned is None else torch.as_tensor(pinned, dtype=x.dtype, device=x.device)
    return out


def project(target: torch.Tensor, r_flex: torch.Tensor | float, r_spread: torch.Tensor | float,
            pinned: torch.Tensor | float = 0.0) -> torch.Tensor:
    """Soft coupling of (N, 28) joint targets, rad: the deviations from the claw limited to +-range.

    Args:
        target: joint targets inside the joint limits; the result then is too, as every joint moves towards the mean
            of joints with the same limits, or towards `pinned`.
        r_flex: range around the four fingers' mean, broadcastable to (N, 3 flexion types, 4 fingers), rad.
        r_spread: range around `pinned`, broadcastable to (N, 5 `PINNED` joints), rad. pinned: as in `couple`.
    """
    flex, pin, out = _FLEX.to(target.device), _PINNED.to(target.device), target.clone()
    clip = lambda x, r: torch.minimum(torch.maximum(x, -r), r)  # noqa: E731
    t = lambda r: torch.as_tensor(r, dtype=target.dtype, device=target.device)  # noqa: E731
    mean = target[:, flex].mean(-1, keepdim=True)  # (N, 3, 1)
    out[:, flex] = mean + clip(target[:, flex] - mean, t(r_flex))
    out[:, pin] = t(pinned) + clip(target[:, pin] - t(pinned), t(r_spread))
    return out


def deviation(target: torch.Tensor, pinned: torch.Tensor | float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """How far (N, 28) targets are from the claw, rad: (N, 3, 1) largest deviation of a finger from the four fingers'
    mean per flexion type, (N, 5) deviation of each pinned joint: the least ranges with which `project` keeps them."""
    x = target[:, _FLEX.to(target.device)]
    return ((x - x.mean(-1, keepdim=True)).abs().amax(-1, keepdim=True),
            (target[:, _PINNED.to(target.device)] - torch.as_tensor(pinned, device=target.device)).abs())
