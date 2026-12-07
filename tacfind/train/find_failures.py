"""Per-episode records for the failure analysis of a target-finding run (`scripts/evaluate.py --failures <dir>`).

Replays the mean-action rollouts of `find_eval.py` (same seed, same worlds: the same episodes) with `FailureRecorder`,
which adds to `FindRecorder`'s rows what is needed to say where an episode broke down: per scene object the first
touch, the first lift, the number of carries, the steps under the pads, the highest confidence while touching it and
the closest tcp approach; the start positions of the tcp and the objects with their sizes; per carry its world,
episode, slot, start, highest confidence and the object's height and pad contacts at the release. For a scene-set
actor (v18) also the scene statistics it acted on (`networks/scene_set.STATS`): per carry at the lift, 1 s into it and
at its last carried step, per scene object the highest p_target while touching it, per episode at its end. For any
actor also the search and grid-memory trace `m_*` (`diagnostics/memory_trace.py`: v19's grid driven by the actor's own
inputs, so a memoryless actor gets the same coverage numbers). Written as
`<dir>/failures_<split>.npz`; classified by `tacfind/report/failures.py`. `find_eval(..., failures=<dir>)` records
them in the evaluation's own mean-action rollouts instead (the same episodes, without the replay).
"""

import json
from pathlib import Path

import numpy as np
import torch

from tacfind.diagnostics.memory_trace import MemoryTrace
from tacfind.train.find_eval import FindRecorder, play
from tacfind.train.find_metrics import condition_tables


class FailureRecorder(FindRecorder):
    """`FindRecorder` with the extra per-episode and per-carry fields of the failure analysis (module docstring)."""

    def __init__(self, tr, episodes: int, film: int = 0, keep: int = 0, stride: int = 2):
        super().__init__(tr, episodes, film, keep, stride)
        n, k, dev = self.env.n, self.env.k, tr.dev
        full = lambda v, *s: torch.full((n, *s), v, dtype=torch.float32, device=dev)  # noqa: E731
        self.x = {"t_touch": full(-1.0, k), "t_lift": full(-1.0, k), "n_lift": full(0.0, k), "dmin": full(9.0, k),
                  "conf_on_max": full(-1.0, k), "on_s": full(0.0, k), "tcp0": full(0.0, 3), "pos0": full(0.0, k, 3),
                  "radius": full(0.0, k), "c_start": full(0.0, k), "c_max": full(0.0, k)}
        self.conf = full(0.0)
        self.full = full
        self.trace = MemoryTrace(tr)

    def _scene_stats(self, on: torch.Tensor, up: torch.Tensor, start: torch.Tensor, n_now: torch.Tensor) -> None:
        """Track the scene statistics (N, 4) the actor acted on (scene-set actor only) per carry and touch."""
        rel = self.out.get("rel")
        if rel is None:
            return
        rel, x, k = rel.float()[:, None], self.x, self.env.k  # (N, 1, 4)
        if "rel0" not in x:
            x |= {"rel0": self.full(0.0, k, 4), "rel1": self.full(0.0, k, 4), "rel_last": self.full(0.0, k, 4),
                  "p_on_max": self.full(-1.0, k)}
        x["p_on_max"] = torch.where(on, torch.maximum(x["p_on_max"], rel[..., 0]), x["p_on_max"])
        x["rel0"] = torch.where(start[..., None], rel, x["rel0"])
        x["rel1"] = torch.where((up & (n_now == self.one_s))[..., None], rel, x["rel1"])
        x["rel_last"] = torch.where(up[..., None], rel, x["rel_last"])

    def __call__(self, action: torch.Tensor):
        env, x = self.env, self.x
        rows = torch.arange(env.n, device=env.device)[:, None]
        tcp, pos = env.sim.site_xpos[:, env.tcp_site], env.sim.xpos[rows, env.obj_body[env.active]]  # pre-step, m
        first = (self.acc["steps"] == 0)[:, None]
        x["tcp0"] = torch.where(first, tcp, x["tcp0"])
        x["pos0"] = torch.where(first[..., None], pos, x["pos0"])
        x["radius"] = torch.where(first, env.clouds[env.lib_of(env.active), :, :3].norm(dim=-1).amax(-1), x["radius"])
        x["dmin"] = torch.minimum(x["dmin"], (pos - tcp[:, None]).norm(dim=-1))
        self.trace.before(self.tr.obs, torch.sigmoid(self.out["conf_logit"].float()))
        out = super().__call__(action)
        done = out[2]
        self.trace.after(out[3], done)
        for key, v in x.items():  # a new episode starts from its defaults
            fresh = {"t_touch": -1.0, "t_lift": -1.0, "dmin": 9.0, "conf_on_max": -1.0, "p_on_max": -1.0}.get(key, 0.0)
            x[key] = torch.where(done.view(-1, *[1] * (v.dim() - 1)), fresh, v)
        return out

    def _carries(self, up, picked, done, conf, scene, present, tslot):
        a, x, last = self.acc, self.x, self.env.last
        t = a["steps"].float()[:, None] * self.dt  # (N, 1) s since the episode start, this step
        on = a["touched"] & ((last["tip_obj"][:, :, None] == scene[:, None]) & (scene[:, None] >= 0)).any(1)
        x["t_touch"] = torch.where(a["touched"] & (x["t_touch"] < 0), t, x["t_touch"])
        x["on_s"] += on * self.dt
        x["conf_on_max"] = torch.where(on, torch.maximum(x["conf_on_max"], conf[:, None]), x["conf_on_max"])
        n_prev = a["carry"]
        start = up & (n_prev == 0)
        x["t_lift"] = torch.where(start & (x["t_lift"] < 0), t, x["t_lift"])
        x["n_lift"] += start
        x["c_start"] = torch.where(start, t, x["c_start"])
        x["c_max"] = torch.where(up, torch.maximum(x["c_max"] * ~start, conf[:, None]), x["c_max"])
        n_now = torch.where(up, n_prev + 1, 0)
        self._scene_stats(on, up, start, n_now)
        ended = up & done[:, None]
        rec = (((n_prev > 0) & ~up) | ended) & (self.ep < self.episodes)[:, None]
        ev = super()._carries(up, picked, done, conf, scene, present, tslot)
        if ev is None:
            return None
        w, k = rec.nonzero(as_tuple=True)  # same order as the parent's rows
        pads = (last["tip_obj"][w] == scene[w, k][:, None]).sum(1)
        ev |= {"world": w, "ep": self.ep[w], "slot": k, "t_start": x["c_start"][w, k], "conf_max": x["c_max"][w, k],
               "h_release": last["height"][w, k], "pads_release": pads}
        if "rel0" in x:  # at the lift, 1 s in (the last carried step if shorter), the last carried step
            long = (torch.where(ended, n_now, n_prev)[w, k] >= self.one_s)[:, None]
            ev |= {"rel0": x["rel0"][w, k], "rel1": torch.where(long, x["rel1"][w, k], x["rel_last"][w, k]),
                   "rel_last": x["rel_last"][w, k]}
        return ev

    def _episodes(self, d, info, scene, present, tlib, z_t, conf, picked) -> None:
        super()._episodes(d, info, scene, present, tlib, z_t, conf, picked)
        skip = ("c_start", "c_max", "rel0", "rel1", "rel_last")
        self.episode_rows[-1] |= {k: v[d].cpu() for k, v in self.x.items() if k not in skip} | self.trace.rows(d)
        if "rel" in self.out:
            self.episode_rows[-1]["rel_end"] = self.out["rel"].float()[d].cpu()


def failure_records(cfg, out: Path, split: str, episodes: int, seed: int = 0) -> dict:
    """Mean-action rollouts with the target on the table and without it; writes `out`/failures_<split>.npz.

    Args:
        cfg: the run's config with `init_from` = its checkpoint. split: "train" | "heldout".
        episodes: episodes per world (the evaluation's --find-episodes). seed: the evaluation's seed.
    Returns:
        {condition: outcome counts}, to compare with the published evaluation.
    """
    from tacfind.viz.showcase import build
    tr = build(cfg, split, cfg.n_envs, {"env.objects.sets": None, "init_only": None, "heldout_probe.every": 0,
                                        "env.render.view_size": [320, 240]})  # as find_eval
    names = {int(j): o.family for j, o in zip(tr.env.lib_ids, tr.env.split_objects)}
    recs = {absent: play(tr, False, absent, episodes, seed, recorder=FailureRecorder) for absent in (False, True)}
    tr.close()
    return save_records(recs, names, out, split)


def save_records(recs: dict, names: dict[int, str], out: Path, split: str) -> dict:
    """Write the records of the present / absent rollouts ({absent: FailureRecorder}) as `out`/failures_<split>.npz.

    Returns:
        {condition: outcome counts}.
    """
    arrays, counts = {"names": np.array(json.dumps(names))}, {}
    for absent, rec in recs.items():
        ep, ev = rec.records()
        cond = "absent" if absent else "present"
        arrays |= {f"{cond}/ep/{k}": v for k, v in ep.items()} | {f"{cond}/carry/{k}": v for k, v in ev.items()}
        counts[cond] = {k: v["k"] for k, v in condition_tables(ep, ev, not absent, names)["outcomes"].items()
                        if isinstance(v, dict) and "k" in v}
        print(f"failures {split} {cond}: {counts[cond]}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"failures_{split}.npz", **arrays)
    return counts
