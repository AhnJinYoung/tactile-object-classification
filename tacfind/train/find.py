"""Trainer helpers of the target-finding task (`env.collect.target`, envs/target_gate.py): the confidence the actor saw
at the task's events, summed for the logged means (`logger.rates`), the scene candidates of a scene-set actor and its
statistics during holds (`policy=scene_set`, networks/scene_set.py), and the caption of the rollout videos.

Called from `Trainer.collect` / `Trainer._frame`; everything but the caption stays on the env device.
"""

import torch

from tacfind.networks.scene_set import Candidates, scene_top1
from tacfind.networks.target_encoder import TargetCode
from tacfind.train.logger import CONF_EVENTS, HOLD_EVENTS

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


def candidates(w: dict, lib_pos: torch.Tensor, code: TargetCode) -> Candidates:
    """The scene candidates of a batch of windows.

    Args:
        w: windows (`Rollout.window`) with "scene" (B, S) and "target" (B,) object indices (-1 = empty slot).
        lib_pos: object index -> library row of the split. code: the split library's codes (encoded once).
    """
    scene = torch.where(w["scene"] >= 0, lib_pos[w["scene"].clamp(min=0)], -1)
    return Candidates(code, scene, lib_pos[w["target"]])


def add_rel_sums(s: dict, info: dict, out: dict, scene: torch.Tensor, lib_pos: torch.Tensor) -> None:
    """Add the scene statistics p_target and margin summed over the worlds holding the target / a distractor, and the
    count of held steps whose candidate argmax is the held object, to the rollout sums `s` ("c/rel_<stat>_<event>",
    "c/n_<event>"; "c/rel_top1_hold", "c/n_hold").

    Args:
        info: env step info ("f/hold_target", "f/hold_distractor", "slot_up" (N, K) before any reset).
        out: the step's actor outputs ("rel" (N, 4), "top1" (N,) library row of the candidate argmax).
        scene: (N, K) object index per slot of the window acted on (-1 = empty). lib_pos: object -> library row.
    """
    add = lambda k, v: s.__setitem__(k, s.get(k, 0.0) + v)  # noqa: E731
    for k in HOLD_EVENTS:
        flag = info[f"f/{k}"].float()
        add(f"c/rel_p_target_{k}", (out["rel"][:, 0] * flag).sum())
        add(f"c/rel_margin_{k}", (out["rel"][:, 1] * flag).sum())
        add(f"c/n_{k}", flag.sum())
    up = info["slot_up"]
    held = scene.gather(1, up.float().argmax(1, keepdim=True))[:, 0]
    add("c/rel_top1_hold", ((lib_pos[held.clamp(min=0)] == out["top1"]) & up.any(1) & (held >= 0)).float().sum())
    add("c/n_hold", up.any(1).float().sum())


class FindCaption:
    """Caption of one world's video frames: target, touched object, confidence (a bar), the step's reward terms, and
    the outcome of the last episode (success / wrong pick / timeout / failure), held for `OUTCOME_FRAMES` frames.

    Args:
        env: the environment (`env.last`: the step that led to the frame). names: library index -> object name.
    """

    def __init__(self, env, names: dict[int, str]):
        self.env, self.names, self.outcome, self.left = env, names, "", 0

    def __call__(self, i: int, obs: dict, conf: float, head: str,
                 rel: tuple[float, float] | None = None) -> tuple[dict, list[str]]:
        """Bars and caption lines of world i's frame.

        Args:
            obs: the observation of the frame (its "target" library index, "pts_valid"). conf: the confidence the
                actor sees (or would see, blind) on this frame. head: the first line's prefix (stage, iteration).
            rel: (p_target, margin) of a scene-set actor on this frame, shown next to the confidence; None: none.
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
                 + (f"p_target {rel[0]:.2f}  margin {rel[1]:+.2f}  " if rel else "")
                 + f"{self.outcome if self.left > 0 else ''}"]
        if last and not fresh:
            lines.append("  ".join(f"{k[2:]} {float(last[k][i]):.2f}" for k in last if k.startswith("r/") and
                                   float(last[k][i])) + f"  reward {float(last['reward'][i]):.2f}")
        else:
            lines.append("(episode start)")
        return {"confidence": conf} | ({"p_target": rel[0]} if rel else {}), lines
