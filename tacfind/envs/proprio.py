"""Hand joint torque: the vendor's joint limits, the optional hard torque cap of the finger servos, and the joint
torque observation (`obs_groups: hand_tau`) as the real hand reports it.

Vendor facts (Sharpa Hand User Manual, sharpa-robotics.github.io/sharpa-docs, "Hand Control" and section 5.2; URDF
of github.com/sharpa-robotics/sharpa-urdf-usd-xml, wave_01): the SDK's `get_states()` returns joint angles,
velocities and torques at 500 Hz; the torque is "estimated from motor current" by default (MCP / thumb CMC can use
integrated force sensors: noise <= 0.003 N m RMS fingers, <= 0.005 thumb; error +-(1 % FSR + 5 % reading), FSR 3 /
5 N m). Maximum active fingertip force 20 N. No per-joint torque rating is published; the URDF effort limits below
are the vendor model's values, not a datasheet rating.

The simulated torque is the position servo's output, gain x ctrl + bias (kp (target - q) - kv qd), clipped to the
actuator's force range when limited: what MuJoCo applies as `actuator_force` (gear 1 joint transmissions).
"""

import re

import mujoco
import numpy as np
import torch

# vendor URDF effort (N m) by joint-name pattern, first match wins
URDF_EFFORT = (("thumb_CMC", 3.3), ("pinky_CMC", 0.5285), ("MCP", 1.864), ("_(PIP|IP)$", 0.638), ("_DIP$", 0.189369))
FINGERTIP_FORCE_MAX = 20.0  # N, the manual's "Maximum Active Fingertip Force"


def effort(joint: str) -> float:
    """Vendor URDF effort limit (N m) of a hand joint name."""
    return next(v for pattern, v in URDF_EFFORT if re.search(pattern, joint))


def cap_torque(hand: mujoco.MjSpec, fraction: float) -> None:
    """Hard limit: every hand position servo's force range = +-fraction x its joint's URDF effort, or the range it
    already has where that is tighter (e.g. `hand_force_cap`)."""
    for act in hand.actuators:
        lim = fraction * effort(act.target)
        if act.forcelimited == mujoco.mjtLimited.mjLIMITED_TRUE:
            lim = min(lim, act.forcerange[1])
        act.forcelimited, act.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-lim, lim]


class HandTorque:
    """Per-step hand joint torque (N, n_hand), N m, from the servo law, with the real sensor's noise (option).

    Args:
        m: the scene model; `act` (n_hand,) hand actuator ids in observation order.
        noise: (absolute N m, relative) std of Gaussian noise: the force-sensor spec is 0.003 N m + 5 % of reading.
        device: torch device. limit: joint name -> N m, what `scale` holds (description.py; default: Sharpa).
    """

    def __init__(self, m: mujoco.MjModel, act: np.ndarray, noise: tuple[float, float], device, limit=effort):
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
        self.gain, self.b1, self.b2 = t(m.actuator_gainprm[act, 0]), t(m.actuator_biasprm[act, 1]), \
            t(m.actuator_biasprm[act, 2])
        limited = m.actuator_forcelimited[act].astype(bool)
        self.lo = t(np.where(limited, m.actuator_forcerange[act, 0], -np.inf))
        self.hi = t(np.where(limited, m.actuator_forcerange[act, 1], np.inf))
        self.names = [m.actuator(int(a)).name.removesuffix("_ctrl") for a in act]
        self.scale = t([limit(n) for n in self.names])
        self.noise = noise

    def __call__(self, ctrl: torch.Tensor, q: torch.Tensor, qd: torch.Tensor,
                 gen: torch.Generator | None = None) -> torch.Tensor:
        """Torque (N, n_hand) N m of the servos at targets `ctrl`, angles `q` (rad) and velocities `qd` (rad/s)."""
        return self.read(torch.clamp(self.gain * ctrl + self.b1 * q + self.b2 * qd, self.lo, self.hi), gen)

    def read(self, tau: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        """The sensor's reading (N, n_hand) of the torques tau (N, n_hand), N m: with its noise."""
        if gen is not None and any(self.noise):
            std = self.noise[0] + self.noise[1] * tau.abs()
            tau = tau + std * torch.randn(tau.shape, generator=gen, device=tau.device)
        return tau
