"""Speed and smoothness of the collect task (`collect.tempo`) and the `skill` schedule that phases them in.

Reward terms (all weights 0: off):
    r/fast     w_fast x (1 - t / timeout) once, at the success: finishing early pays (`collect.grip.tight`: x the
               grip's share of the lift reward, collect.py)
    r/smooth   -skill x (w_jerk x mean over the action dimensions of (a - a_prev)^2
                         + w_motion x mean |hand target change| / hand_step, only while no pad touches an object and
                           nothing is carried: no needless finger motion during the search)
`skill` in [0, 1] (`Skill`, `collect.skill`) follows the success of the search-start episodes: a policy that cannot do the
task yet is not punished for moving. It also moves the shake's pulse range from `shake.scale` to `shake.hard_scale`
(clamp.py). Only a training run sets it (trainer.py); everywhere else it stays 0.
"""

import torch


class Tempo:
    """The two reward terms and their metrics. Args: env: the `BinEnv`. cfg: `collect.tempo`."""

    def __init__(self, env, cfg):
        self.env, self.cfg = env, cfg

    def __call__(self, success: torch.Tensor, free: torch.Tensor, action: torch.Tensor, prev_action: torch.Tensor,
                 skill: float) -> tuple[dict, dict]:
        """Args: success, free: (N,) bool, free = no pad touches an object and nothing is carried. action, prev_action:
        (N, A). Returns the reward terms and the metrics, (N,) each."""
        env, w, da = self.env, self.cfg, action - prev_action
        motion = env.hand_move / env.cfg.hand_step  # (N,) 1: every hand target moves at its largest speed
        early = 1 - env.t.float() / env.max_steps
        smooth = w.w_jerk * da.square().mean(1) + w.w_motion * motion * free
        return ({"r/fast": w.w_fast * early * success, "r/smooth": -skill * smooth},
                {"m/action_change": da.abs().mean(1), "m/hand_target_speed": motion})


class Skill:
    """+`rate` per iteration while the exponential mean of the success rate is at least `goal`, else -`rate`, in [0, 1].

    Args:
        cfg: `collect.skill` (goal, rate, decay). state: a checkpoint's `state()` to continue from, or None.
    """

    def __init__(self, cfg, state: dict | None = None):
        self.cfg = cfg
        self.value, self.success, self.episodes = (state[k] for k in ("value", "success", "episodes")) if state else (
            0.0, 0.0, 0.0)

    def update(self, success: float, episodes: float) -> None:
        """One iteration's successes and finished episodes, over all workers."""
        d = self.cfg.decay  # decayed sums: an iteration in which few episodes end counts little
        self.success, self.episodes = d * self.success + success, d * self.episodes + episodes
        self.value = min(1.0, max(0.0, self.value + (self.cfg.rate if self.mean >= self.cfg.goal else -self.cfg.rate)))

    @property
    def mean(self) -> float:
        """Exponential mean of the success rate."""
        return self.success / max(self.episodes, 1e-6)

    def state(self) -> dict:
        """What a checkpoint stores."""
        return {"value": self.value, "success": self.success, "episodes": self.episodes}
