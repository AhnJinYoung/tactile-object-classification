"""Claw coupling of the four fingers (`env.hand.coupling: claw`), applied to the env's 28 joint-target increments and
to the joint targets, so a v9-format policy (28 outputs) stays loadable.

    jaw      each finger flexion joint type (MCP flexion, PIP, DIP) of index, middle, ring and pinky receives the mean
             of the four fingers' commands, and their targets are re-synchronised to their mean after every update
             (and at reset), so no drift can open a scissor between adjacent fingers
    pinned   finger abduction (MCP_AA of the four fingers, target 0) and the pinky's palm joint (CMC, target
             `hand.pinky_cmc`) keep fixed targets; their commands are ignored
    thumb    all five thumb joints keep their own commands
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
