"""Pick gate at evaluation time (`scripts/evaluate.py --run <find run> --pick-gate <dir> --gate-taus ...`): how much a
pure decision change gains with frozen weights, and the per-carry confidence statistics of the operating-point
analysis (`confuse_report.py`).

`GateRecorder` is `FindRecorder` plus, per carry, the mean confidence over the carry, the mean over its last 1 s and
the confidence at its end, and a gate: when the task's hold timer would complete a pick at this step (the hold
counter one step short of `hold_time`) and the gate statistic is below tau, the counter is set back to 0. The object
then has to be held another full `hold_time` and is judged again; the episode runs to its time limit. Nothing else
changes (actor, physics, rewards are untouched). tau = 0 is the ungated policy and gives the statistics.
Statistics: "now" = the confidence the actor acts on at that step; "mean" = the mean over the carry so far.
"""

import json
from pathlib import Path

import numpy as np
import torch

from tacfind.train.find_eval import FindRecorder, _build, _json, play
from tacfind.train.find_metrics import condition_tables, split_tables


class GateRecorder(FindRecorder):
    """`FindRecorder` with the carry statistics and the hold-timer gate (module docstring); set `tau`, `stat`."""

    tau, stat = 0.0, "now"

    def __init__(self, tr, episodes: int, film: int = 0, keep: int = 0, stride: int = 2):
        super().__init__(tr, episodes, film, keep, stride)
        n, k, dev = self.env.n, self.env.k, tr.dev
        self.x = {"sum": torch.zeros(n, k, device=dev), "ring": torch.zeros(n, k, self.one_s, device=dev),
                  "gated": torch.zeros(n, k, device=dev)}
        self.ep_gated = torch.zeros(n, device=dev)

    def __call__(self, action: torch.Tensor):
        task, a = self.env.task, self.acc
        conf = torch.sigmoid(self.out["conf_logit"].float())[:, None]  # (N, 1) what the actor acts on now
        stat = conf if self.stat == "now" else (self.x["sum"] + conf) / (a["carry"] + 1)
        due = task.hold == task.hold_steps - 1  # (N, K): a pick completes this step if the hold goes on
        block = due & (stat < self.tau)
        task.hold = torch.where(block, 0, task.hold)
        self.x["gated"] += block
        self.ep_gated += block.sum(1)
        out = super().__call__(action)
        self.ep_gated *= ~out[2]
        return out

    def _carries(self, up, picked, done, conf, scene, present, tslot):
        x, n_prev = self.x, self.acc["carry"]
        ring = x["ring"]
        ring = torch.where(up[..., None], torch.cat([ring[..., 1:], conf[:, None, None].expand_as(ring[..., :1])], -1),
                           ring)
        ev = super()._carries(up, picked, done, conf, scene, present, tslot)  # updates acc["carry"]
        n_now = self.acc["carry"]
        rec = (((n_prev > 0) & ~up) | (up & done[:, None])) & (self.ep < self.episodes)[:, None]
        length = torch.where(up, n_now, n_prev).clamp(min=1)
        s = x["sum"] + conf[:, None] * up
        out = None
        if ev is not None:
            w, k = rec.nonzero(as_tuple=True)
            m = length[w, k].clamp(max=self.one_s)
            out = ev | {"world": w, "ep": self.ep[w], "conf_mean": s[w, k] / length[w, k],
                        "conf_last1": ring[w, k].sum(1) / m,
                        "conf_end": self.acc["conf_last"][w, k], "gated": x["gated"][w, k]}
        live = up & ~done[:, None]
        x["sum"], x["ring"], x["gated"] = s * live, ring * live[..., None], x["gated"] * live
        return out

    def _episodes(self, d, info, scene, present, tlib, z_t, conf, picked) -> None:
        super()._episodes(d, info, scene, present, tlib, z_t, conf, picked)
        self.episode_rows[-1]["gated"] = self.ep_gated[d].cpu()


def gate_eval(cfg, out: Path, split: str, taus: list[float], stat: str, episodes: int, seed: int = 0) -> dict:
    """Mean-action rollouts, target present and absent, for every tau (same seed and worlds as `find_eval`).

    Writes `out`/gate_<split>.json (per tau: outcome tables per condition, pooled detection table) and
    `out`/gate_<split>_<tau>.npz (episode and carry records). Returns the json.
    """
    tr, names = _build(cfg, split)
    res = {"split": split, "stat": stat, "episodes_per_world": episodes, "worlds": tr.N, "seed": seed, "taus": {}}
    out.mkdir(parents=True, exist_ok=True)
    for tau in taus:
        GateRecorder.tau, GateRecorder.stat = tau, stat
        recs, arrays, row = {}, {}, {}
        for absent in (False, True):
            rec = play(tr, False, absent, episodes, seed, recorder=GateRecorder)
            recs[absent], cond = rec.records(), "absent" if absent else "present"
            row[cond] = condition_tables(*recs[absent], not absent, names)["outcomes"]
            arrays |= {f"{cond}/{kind}/{k}": v for kind, r in zip(("ep", "carry"), recs[absent]) for k, v in r.items()}
            print(f"gate {split} tau {tau} {cond}: {json.dumps(row[cond], default=_json)}", flush=True)
        row["pooled"] = split_tables(recs[False], recs[True], names)["detection"]
        res["taus"][f"{tau:g}"] = row
        np.savez_compressed(out / f"gate_{split}_{tau:g}.npz", names=np.array(json.dumps(names)), **arrays)
        (out / f"gate_{split}.json").write_text(json.dumps(res, indent=1, default=_json))
    tr.close()
    return res
