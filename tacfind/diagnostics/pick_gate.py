"""Pick gate at evaluation time (`scripts/evaluate.py --run <find run> --pick-gate <dir> --gate-taus ...`): how much a
pure decision change gains with frozen weights, and the per-carry confidence statistics of the operating-point
analysis (`confuse_report.py`).

`GateRecorder` is `FindRecorder` plus, per carry, the mean confidence over the carry, the mean over its last 1 s and
the confidence at its end, and a gate: when the task's hold timer would complete a pick at this step (the hold
counter one step short of `hold_time`) and the gate statistic is below tau, the counter is set back to 0. The object
then has to be held another full `hold_time` and is judged again; the episode runs to its time limit. Nothing else
changes (actor, physics, rewards are untouched). tau None ("off") is the ungated policy and gives the statistics.
Statistics: "now" = the confidence the actor acts on at that step; "mean" = the mean over the carry so far;
"margin" (needs `scene`) = b_t - max b_k over the other scene objects, where b_k is the matcher's confidence for the
held touch with object k's cloud as the target (the matcher run once per split object on the same touch).
With `scene`, every carry also records at its last carried step b_k and cos(e_touch, z_k) for every split object k
("b_all", "cos_all"; the scene-relative and catalogue analyses of `gate_report.py`).
"""

import json
from pathlib import Path

import numpy as np
import torch

from tacfind.train.find_eval import FindRecorder, _build, _json, play
from tacfind.train.find_metrics import condition_tables, split_tables


class GateRecorder(FindRecorder):
    """`FindRecorder` with the carry statistics and the hold-timer gate (module docstring); set `tau`, `stat`."""

    tau, stat, scene = None, "now", False

    def __init__(self, tr, episodes: int, film: int = 0, keep: int = 0, stride: int = 2):
        super().__init__(tr, episodes, film, keep, stride)
        n, k, dev, n_lib = self.env.n, self.env.k, tr.dev, len(tr.clouds)
        self.x = {"sum": torch.zeros(n, k, device=dev), "ring": torch.zeros(n, k, self.one_s, device=dev),
                  "gated": torch.zeros(n, k, device=dev)}
        self.ep_gated = torch.zeros(n, device=dev)
        self.b_all, self.cos_all = torch.zeros(n, n_lib, device=dev), torch.zeros(n, n_lib, device=dev)
        if self.scene:
            with torch.no_grad():
                self.code = tr.model.encode_target(tr.clouds)

    def _perceive(self, *args):
        p = super()._perceive(*args)
        self.ztaps.append(p.z_touch)
        return p

    def _act_all(self, t: int, code) -> dict:
        self.ztaps = []
        out = super()._act_all(t, code)
        self.out["z_touch"] = torch.cat(self.ztaps)
        return out

    @torch.no_grad()
    def _scene_conf(self) -> None:
        """b_k and cos(e_touch, z_k) for every split object k, in the worlds carrying something now."""
        c = (self.acc["carry"] > 0).any(1).nonzero()[:, 0]
        if not len(c):
            return
        m = self.tr.model.matcher
        tokens, mask, _, _ = m.embed(self.out["z_touch"][c], None, None)
        b = torch.stack([m.confidence(self.code[torch.full((len(c),), y, device=c.device)], tokens, mask)[1]
                         for y in range(len(self.code.z))], 1)
        self.b_all[c] = torch.sigmoid(b.float())
        self.cos_all[c] = torch.nn.functional.normalize(self.out["e_touch"][c].float(), dim=-1) @ self.zn.T

    def _margin(self) -> torch.Tensor:
        """(N, 1) b_t - max over the other scene objects of b_k (target absent: over all scene objects)."""
        env, pos = self.env, self.tr.lib_pos
        t = pos[env.target_lib()]
        sp = torch.where(env.slot_valid, pos[env.lib_of(env.active)], -1)  # (N, K)
        bk = self.b_all.gather(1, sp.clamp(min=0)).masked_fill((sp < 0) | (sp == t[:, None]), -1.0)
        return (self.b_all.gather(1, t[:, None])[:, 0] - bk.amax(1))[:, None]

    def __call__(self, action: torch.Tensor):
        task, a = self.env.task, self.acc
        conf = torch.sigmoid(self.out["conf_logit"].float())[:, None]  # (N, 1) what the actor acts on now
        if self.scene:
            self._scene_conf()
        stat = {"now": lambda: conf, "mean": lambda: (self.x["sum"] + conf) / (a["carry"] + 1),
                "margin": self._margin}[self.stat]()
        due = task.hold == task.hold_steps - 1  # (N, K): a pick completes this step if the hold goes on
        block = due & (stat < self.tau) if self.tau is not None else torch.zeros_like(due)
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
            if self.scene:
                out |= {"b_all": self.b_all[w], "cos_all": self.cos_all[w]}
        live = up & ~done[:, None]
        x["sum"], x["ring"], x["gated"] = s * live, ring * live[..., None], x["gated"] * live
        return out

    def _episodes(self, d, info, scene, present, tlib, z_t, conf, picked) -> None:
        super()._episodes(d, info, scene, present, tlib, z_t, conf, picked)
        self.episode_rows[-1]["gated"] = self.ep_gated[d].cpu()


def gate_eval(cfg, out: Path, split: str, taus: list[float | None], stat: str, episodes: int, scene: bool = False,
              seed: int = 0) -> dict:
    """Mean-action rollouts, target present and absent, for every tau (same seed and worlds as `find_eval`).

    Writes `out`/gate_<split>.json (per tau: outcome tables per condition, pooled detection table) and
    `out`/gate_<split>_<tau>.npz (episode and carry records; tau None = "off"). Returns the json.
    """
    tr, names = _build(cfg, split)
    tag = f"{stat}_scene" if scene else stat
    res = {"split": split, "stat": stat, "scene": scene, "episodes_per_world": episodes, "worlds": tr.N, "seed": seed,
           "taus": {}}
    out.mkdir(parents=True, exist_ok=True)
    for tau in taus:
        GateRecorder.tau, GateRecorder.stat, GateRecorder.scene = tau, stat, scene
        name = "off" if tau is None else f"{tau:g}"
        recs, arrays, row = {}, {}, {}
        for absent in (False, True):
            rec = play(tr, False, absent, episodes, seed, recorder=GateRecorder)
            recs[absent], cond = rec.records(), "absent" if absent else "present"
            row[cond] = condition_tables(*recs[absent], not absent, names)["outcomes"]
            arrays |= {f"{cond}/{kind}/{k}": v for kind, r in zip(("ep", "carry"), recs[absent]) for k, v in r.items()}
            print(f"gate {split} {tag} tau {name} {cond}: {json.dumps(row[cond], default=_json)}", flush=True)
        row["pooled"] = split_tables(recs[False], recs[True], names)["detection"]
        res["taus"][name] = row
        np.savez_compressed(out / f"gate_{split}_{tag}_{name}.npz", names=np.array(json.dumps(names)), **arrays)
        (out / f"gate_{split}_{tag}.json").write_text(json.dumps(res, indent=1, default=_json))
    tr.close()
    return res
