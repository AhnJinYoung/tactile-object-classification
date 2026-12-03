"""Trainer helpers of the target-finding task (`env.collect.target`, envs/target_gate.py): the confidence the actor saw
at the task's events, summed for the logged means (`logger.rates`), and the caption of the rollout videos.

Called from `Trainer.collect` / `Trainer._frame`; everything but the caption stays on the env device.
"""

import torch

from tacfind.train.logger import CONF_EVENTS

OUTCOME_FRAMES = 30  # frames the last episode's outcome stays in the caption (1.5 s at 20 Hz)


def add_conf_sums(s: dict, info: dict, conf_logit: torch.Tensor) -> None:
    """Add the confidence summed over the worlds at each event of the step, and the event counts, to the rollout
    sums `s` ("c/conf_<event>", "c/n_<event>"; events `CONF_EVENTS`, flags "f/<event>" of the step).

    Args:
        s: rollout sums (device scalars). info: env step info with the "f/..." flags (N,) bool.
        conf_logit: (N,) the matcher's confidence logit on the window the action was chosen from.
    """
    conf = torch.sigmoid(conf_logit.float())
    for k in CONF_EVENTS:
        flag = info[f"f/{k}"].float()
        s[f"c/conf_{k}"] = s.get(f"c/conf_{k}", 0.0) + (conf * flag).sum()
        s[f"c/n_{k}"] = s.get(f"c/n_{k}", 0.0) + flag.sum()


class FindCaption:
    """Caption of one world's video frames: target, touched object, confidence (a bar), the step's reward terms, and
    the outcome of the last episode (success / wrong pick / timeout / failure), held for `OUTCOME_FRAMES` frames.

    Args:
        env: the environment (`env.last`: the step that led to the frame). names: library index -> object name.
    """

    def __init__(self, env, names: dict[int, str]):
        self.env, self.names, self.outcome, self.left = env, names, "", 0

    def __call__(self, i: int, obs: dict, conf: float, head: str) -> tuple[dict, list[str]]:
        """Bars and caption lines of world i's frame.

        Args:
            obs: the observation of the frame (its "target" library index, "pts_valid"). conf: the confidence the
                actor sees (or would see, blind) on this frame. head: the first line's prefix (stage, iteration).
        """
        last, fresh = self.env.last, bool(obs["first"][i])
        if last and bool(last["done"][i]):  # the episode just ended: the frame already shows the next one
            kind = ("SUCCESS" if bool(last["success"][i]) else "WRONG PICK" if bool(last["wrong_pick"][i]) else
                    "TIMEOUT" if bool(last["timeout"][i]) else "FAILURE (wedge / force)")
            self.outcome, self.left = f"last episode: {kind}", OUTCOME_FRAMES
        self.left -= 1
        touched = int(last["touched"][i]) if last and not fresh else -1
        target = int(obs["target"][i])
        pads = "".join("TIMRP"[k] if obs["pts_valid"][i, k] else "." for k in range(5))
        on = "(TARGET)" if touched == target else "(distractor)" if touched >= 0 else ""
        lines = [f"{head}  t {float(self.env.t[i]) * self.env.cfg.timestep * self.env.cfg.substeps:4.1f} s  "
                 f"target: {self.names.get(target, target)}  pads {pads}",
                 f"touching: {self.names.get(touched, '-') if touched >= 0 else '-'} {on}  confidence {conf:.2f}  "
                 f"{self.outcome if self.left > 0 else ''}"]
        if last and not fresh:
            lines.append("  ".join(f"{k[2:]} {float(last[k][i]):.2f}" for k in last if k.startswith("r/") and
                                   float(last[k][i])) + f"  reward {float(last['reward'][i]):.2f}")
        else:
            lines.append("(episode start)")
        return {"confidence": conf}, lines
