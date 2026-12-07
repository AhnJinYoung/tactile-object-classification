"""Target gate of the collect reward (`env.collect.target`): the target-finding task built on v12's collect task.

Sits inside `CollectTask` (collect.py). With the gate on, a world's target slot decides what pays and how it ends:
grab-type shaping (grab, lift, clamp, pinch, thumb_touch) is paid only on the target; exploration shaping (sense,
new_point, new_object) and the safety terms stay as they are for every object. Holding the target as v12's success
(clamp, lift_height, hold_time under the shake) is a success: +`success`; holding a distractor the same way is a wrong
pick: `wrong_pick`, a terminal end (no bootstrap). While a distractor is carried off the table the hand pays
`w_carry_distractor` per step. It also emits the task's per-episode metrics and, per step, the flags the trainer
pairs with the matcher's confidence ("f/...": touching the target / a distractor, a lift starting and on what).
"""

import torch


class TargetGate:
    """Per-world episode memory of the target task (objects touched, objects lifted, the previous carry).

    Args:
        env: the `BinEnv` (target slot, filled slots, episode clock). cfg: `env.collect.target`.
    """

    def __init__(self, env, cfg):
        self.env, self.c = env, cfg
        z = lambda: torch.zeros(env.n, env.k, dtype=torch.bool, device=env.device)  # noqa: E731
        self.touched, self.lifted, self.up_prev = z(), z(), z()
        self.dwell = torch.zeros(env.n, dtype=torch.long, device=env.device)  # steps on the target before its lift

    def reset(self, mask: torch.Tensor) -> None:
        """Clear the memory of the worlds in `mask` (N,) at their episode start."""
        keep = ~mask[:, None]
        self.touched, self.lifted, self.up_prev = self.touched & keep, self.lifted & keep, self.up_prev & keep
        self.dwell = self.dwell * ~mask

    def is_target(self) -> torch.Tensor:
        """(N, K) bool: the target's slot (filled slots only; none when the target is not on the table)."""
        env = self.env
        return torch.nn.functional.one_hot(env.target, env.k).bool() & env.slot_valid & env.target_present[:, None]

    def outcome(self, done_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Held-to-the-end flags (N, K) -> success (target) and wrong pick (a distractor), (N,) bool each."""
        tgt = self.is_target()
        return (done_k & tgt).any(1), (done_k & ~tgt).any(1)

    def __call__(self, touch: torch.Tensor, up: torch.Tensor, success: torch.Tensor, wrong: torch.Tensor,
                 done: torch.Tensor, timeout_end: torch.Tensor) -> tuple[dict, dict]:
        """Outcome rewards, the distractor-carry penalty and the metrics of the step just taken (before any reset).

        Args:
            touch: (N, 5, K) pad-object contact. up: (N, K) carried off the table (what the lift counts).
            success, wrong, done: (N,) bool episode ends. timeout_end: (N,) the episode ended by the time limit only.
        Returns:
            reward terms "r/target_success", "r/wrong_pick", "r/carry_distractor" (N,) each; logged fields: "ep/..."
            per finished episode ("distractors_released": distractors touched but never lifted in the episode),
            "c/..." event counts (with "target_dwell_s": s of pad contact on the target before its first lift, of
            finished episodes that touched it), "m/carry_distractor_frac" per step, "f/..." (N,) bool per-step flags
            for the confidence and scene metrics (trainer), "slot_up" (N, K) the carried objects (evaluation,
            `train/find_eval.py`).
        """
        env, tgt = self.env, self.is_target()
        valid = env.slot_valid
        on = touch.any(1) & valid  # (N, K) a pad on this object
        self.dwell += ((on & tgt) & ~((self.lifted | up) & tgt)).any(1).long()  # until the target's first lift
        self.touched |= on
        self.lifted |= up
        start = up & ~self.up_prev  # (N, K) a carry begins
        self.up_prev = up.clone()
        carry_d = (up & ~tgt).any(1)
        t = env.t.float() * env.cfg.timestep * env.cfg.substeps
        n_obj = valid.sum(1).clamp(min=1).float()
        episode = {"ep/target_touched": (self.touched & tgt).any(1).float() * done,
                   "ep/distractors_released": (self.touched & ~self.lifted & ~tgt & valid).sum(1).float() * done,
                   "ep/chance": done / n_obj}
        dt = env.cfg.timestep * env.cfg.substeps
        on_target = (self.touched & tgt).any(1) & done
        counts = {"c/timeout_end": timeout_end.float(), "c/success_s": t * success,
                  "c/target_dwell_s": self.dwell * dt * on_target, "c/target_dwell_n": on_target.float(),
                  "c/lift_start": start.any(1).float(), "c/lift_start_target": (start & tgt).any(1).float(),
                  "m/carry_distractor_frac": carry_d.float()}
        flags = {"f/touch_target": (on & tgt).any(1), "f/touch_distractor": (on & ~tgt).any(1),
                 "f/lift_target": (start & tgt).any(1), "f/lift_distractor": (start & ~tgt).any(1),
                 "f/hold_target": (up & tgt).any(1), "f/hold_distractor": (up & ~tgt).any(1), "slot_up": up}
        terms = {"r/target_success": self.c.success * success.float(),
                 "r/wrong_pick": self.c.wrong_pick * wrong.float(),
                 "r/carry_distractor": self.c.w_carry_distractor * carry_d.float()}
        return terms, episode | counts | flags
