"""Evaluation of a target-finding run (`scripts/evaluate.py --find-eval`): the trained actor with frozen weights plays
a fixed number of episodes per world in scenes with the target on the table and in scenes without it
(`env.target_absent`: the target encoder gets a split object that is not on the table), with the mean action and with
sampled actions; every finished episode, every carry of an object (a "decision") and, for a few worlds, the display
states for clips are recorded. Tables come from `find_metrics.py`, clips from `tacfind/viz/find_clips.py`.

`FindRecorder` wraps `BinEnv.step`, `Trainer._act_all` and `TacFind.perceive` of one rollout: before each step it
knows the confidence and the touch embedding e_touch the actor acted on; after it, the step's labels. Everything is
accumulated on the env device; finished episodes and carries leave it once per step (masked copies).
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tacfind.train.find_metrics import DEFS, condition_tables, split_tables
from tacfind.train.stages import Stage
from tacfind.train.trainer import Trainer

OUTCOMES = ("target", "other", "none", "fail")  # target picked, another object picked, no pick (timeout), failure
FAILS = ("wedge", "physics", "force")  # carried without a clamp too long; broken physics; pad force limit
BIN_S = 5.0  # s per contact-timeline bin (4 bins over a 20 s episode)
ONE_S = 1.0  # s into a carry at which the second confidence of a decision is read


class FindRecorder:
    """Per-episode and per-carry records of one rollout, and the display states of worlds 0..film-1.

    Args:
        tr: trainer (find task) with the run's weights. episodes: episodes recorded per world (the first ones).
        film: worlds whose first `keep` episodes are stored for clips. keep: see film. stride: steps per frame.
    """

    def __init__(self, tr: Trainer, episodes: int, film: int = 0, keep: int = 0, stride: int = 2):
        env, dev = tr.env, tr.dev
        self.tr, self.env, self.episodes, self.film, self.keep, self.stride = tr, env, episodes, film, keep, stride
        self.dt = env.cfg.timestep * env.cfg.substeps
        self.bin, self.one_s = round(BIN_S / self.dt), round(ONE_S / self.dt)
        with torch.no_grad():
            self.zn = F.normalize(tr.model.encode_target(tr.clouds).z.float(), dim=-1)  # (L, C) split shape codes
        self.step, self.act_all, self.perceive = env.step, tr._act_all, tr.model.perceive
        env.step, tr._act_all, tr.model.perceive = self, self._act_all, self._perceive
        self.taps, self.out = [], None
        n, k = env.n, env.k
        self.ep = torch.zeros(n, dtype=torch.long, device=dev)
        zeros = {"f": lambda *s: torch.zeros(n, *s, device=dev), "b": lambda *s: torch.zeros(n, *s, dtype=torch.bool,
                                                                                            device=dev),
                 "l": lambda *s: torch.zeros(n, *s, dtype=torch.long, device=dev)}
        spec = {"steps": "l", "last_contact": "l", "bins": ("l", 4), "touched": ("b", k), "lifted": ("b", k),
                "on_prev": ("b", k), "sim_sum": ("f", k), "conf_sum": ("f", k), "n_on": ("f", k), "carry": ("l", k),
                "carries": "l", "conf0": ("f", k), "conf1": ("f", k), "conf_last": ("f", k)}
        self.acc = {key: zeros[t[0]](*t[1:]) if isinstance(t, tuple) else zeros[t]() for key, t in spec.items()}
        self.episode_rows, self.event_rows, self.frames = [], [], []

    def close(self) -> None:
        """Unwrap the env, the trainer and the model."""
        self.env.step = self.step
        del self.tr._act_all, self.tr.model.perceive  # instance attributes: the class methods show through again

    def _perceive(self, *args):
        p = self.perceive(*args)
        self.taps.append(p.e_touch)
        return p

    def _act_all(self, t: int, code) -> dict:
        self.taps = []
        out = self.act_all(t, code)
        self.out = out | {"e_touch": torch.cat(self.taps)}
        return out

    def __call__(self, action: torch.Tensor):
        env, a = self.env, self.acc
        scene = torch.where(env.slot_valid, env.lib_of(env.active), -1)  # (N, K) library index, -1 empty
        present, tslot, tlib = env.target_present.clone(), env.target.clone(), env.target_lib()
        z_t = self.zn[self.tr.lib_pos[tlib]]  # (N, C) shape code of the target given to the networks
        conf = torch.sigmoid(self.out["conf_logit"].float())  # (N,) the confidence the actor acted on
        e = F.normalize(self.out["e_touch"].float(), dim=-1)
        cos = (e * z_t).sum(1)  # (N,) touch vs target shape
        obs, reward, done, info = self.step(action)
        up, picked = info["slot_up"], info["slot_picked"]  # (N, K) carried / held to the end
        on = ((info["tip_obj"][:, :, None] == scene[:, None]) & (scene[:, None] >= 0)).any(1)  # (N, K) pads on it
        prev = a["on_prev"].float()  # objects under the pads in the window the actor acted on
        a["sim_sum"] += cos[:, None] * prev
        a["conf_sum"] += conf[:, None] * prev
        a["n_on"] += prev
        a["touched"] |= on
        a["lifted"] |= up
        a["steps"] += 1
        contact = on.any(1)
        a["last_contact"] = torch.where(contact, a["steps"], a["last_contact"])
        a["bins"].scatter_add_(1, ((a["steps"] - 1) // self.bin).clamp(max=3)[:, None], contact[:, None].long())
        events = self._carries(up, picked, done, conf, scene, present, tslot)
        a["on_prev"] = on
        d = done & (self.ep < self.episodes)
        if bool(d.any()):
            self._episodes(d, info, scene, present, tlib, z_t, conf, picked)
        if events is not None:
            self.event_rows.append(events)
        for key, v in a.items():  # a new episode starts from zero
            a[key] = v * ~done.view(-1, *[1] * (v.dim() - 1))
        self.ep += done
        if self.keep and bool(((env.t[:self.film] % self.stride == 0) & (self.ep[:self.film] < self.keep)).any()):
            self._frame(info, conf, done, up, e @ self.zn.T)
        return obs, reward, done, info

    def _carries(self, up, picked, done, conf, scene, present, tslot) -> dict | None:
        """Update the carry counters; return the carries that ended this step (None if none). A carry ends when the
        object is released (rejected) or with the episode: held to the end (accepted) or cut off (unresolved)."""
        a = self.acc
        n_prev = a["carry"]
        start = up & (n_prev == 0)
        a["carries"] += start.sum(1)
        a["conf0"] = torch.where(start, conf[:, None], a["conf0"])
        n_now = torch.where(up, n_prev + 1, 0)
        a["conf1"] = torch.where(up & (n_now == self.one_s), conf[:, None], a["conf1"])
        a["conf_last"] = torch.where(up, conf[:, None], a["conf_last"])
        a["carry"] = n_now
        released, ended = (n_prev > 0) & ~up, up & done[:, None]
        rec = (released | ended) & (self.ep < self.episodes)[:, None]
        if not bool(rec.any()):
            return None
        w, k = rec.nonzero(as_tuple=True)
        length = torch.where(ended, n_now, n_prev)[w, k]
        is_t = (k == tslot[w]) & present[w]
        return {"present": present[w], "is_target": is_t, "accepted": (ended & picked)[w, k],
                "unresolved": (ended & ~picked)[w, k], "conf0": a["conf0"][w, k],
                "conf1": torch.where(length >= self.one_s, a["conf1"][w, k], a["conf_last"][w, k]),
                "carry_s": length * self.dt, "object": scene[w, k]}

    def _episodes(self, d, info, scene, present, tlib, z_t, conf, picked) -> None:
        """Append the records of the episodes that ended in worlds `d` (N,) bool."""
        a, lib_pos = self.acc, self.tr.lib_pos
        outcome = torch.where(info["success"], 0, torch.where(info["wrong_pick"], 1, torch.where(
            info["c/timeout_end"] > 0, 2, 3)))
        fail = torch.where(info["c/wedge_end"] > 0, 0, torch.where(info["bad"], 1, 2))
        slot = torch.where(picked.any(1), picked.float().argmax(1), -1)
        shape = (self.zn[lib_pos[scene.clamp(min=0)]] * z_t[:, None]).sum(-1)  # (N, K) shape code cosines
        n_on = a["n_on"].clamp(min=1)
        nan = torch.tensor(float("nan"), device=scene.device)
        row = {"world": torch.arange(len(d), device=d.device), "ep": self.ep, "present": present,
               "target": tlib, "outcome": outcome, "fail": fail, "scene": scene,
               "picked": torch.where(slot >= 0, scene.gather(1, slot.clamp(min=0)[:, None])[:, 0], -1),
               "picked_slot": slot, "t_end": a["steps"] * self.dt, "last_contact": a["last_contact"] * self.dt,
               "bins": a["bins"].float() / self.bin, "touched": a["touched"].sum(1), "lifted": a["lifted"].sum(1),
               "target_touched": (a["touched"] & (scene == tlib[:, None])).any(1) & present,
               "carries": a["carries"], "conf_end": conf, "shape": torch.where(scene >= 0, shape, nan),
               "sim": torch.where(a["n_on"] > 0, a["sim_sum"] / n_on, nan),
               "conf_obj": torch.where(a["n_on"] > 0, a["conf_sum"] / n_on, nan)}
        self.episode_rows.append({k: v[d].cpu() for k, v in row.items()})

    def _frame(self, info, conf, done, up, cos_lib) -> None:
        """Display state of worlds 0..film-1 after this step (a finished world already shows its next episode), with
        what the networks computed before it: confidence, cosines of e_touch to the split's shape codes (N, L) and
        z_diff; for a scene-set actor also b_k per scene slot and its scene statistics; for a memory actor its grid."""
        env, f = self.env, slice(0, self.film)
        keep = ~done[f]
        st = {"qpos": env.sim.qpos[f], "tcp": env.sim.site_xpos[f, env.tcp_site], "pts": env.reading["point_base"][f],
              "pts_valid": env.reading["valid"][f], "active_body": env.obj_body[env.active[f]],
              "target_slot": env.target[f], "target_present": env.target_present[f], "target_lib": env.target_lib()[f],
              "conf": conf[f], "touched": torch.where(keep, info["touched"][f], -1), "carried": up[f].any(1) & keep,
              "hold": info["hold_s"][f] * keep, "t": env.t[f], "ep": self.ep[f], "up": up[f] & keep[:, None],
              "cos_lib": cos_lib[f], "z_diff": self.out["z_diff"][f].float(),
              "on": (env.t[f] % self.stride == 0) & (self.ep[f] < self.keep)}
        if "rel" in self.out:  # scene-set actor: b_k per scene slot (the target's slot: its own confidence), stats
            lg, scene = self.out["cand_logit"][f].float(), torch.where(env.slot_valid, env.lib_of(env.active), -1)[f]
            st |= {"b_scene": torch.where(lg.isinf(), torch.where(scene >= 0, conf[f, None], torch.nan), lg.sigmoid()),
                   "rel": self.out["rel"][f].float()}
        if self.tr.memory is not None:  # memory actor: its grid for the clip's inset
            st |= self.tr.memory.state(f)
        self.frames.append({k: v.detach().cpu().clone() for k, v in st.items()})

    def records(self) -> tuple[dict, dict]:
        """(episodes, carries): dicts of numpy arrays, one row each."""
        cat = lambda rows: {k: torch.cat([r[k] for r in rows]).numpy() for k in rows[0]} if rows else {}  # noqa: E731
        return cat(self.episode_rows), cat([{k: v.cpu() for k, v in r.items()} for r in self.event_rows])


def play(tr: Trainer, deterministic: bool, absent: bool, episodes: int, seed: int, film: int = 0,
         keep: int = 0, stride: int = 2, recorder: type = FindRecorder) -> FindRecorder:
    """Every world plays its first `episodes` episodes from a fresh reset (same seed for every condition and run)."""
    env = tr.env
    env.target_absent = absent
    env.gen.manual_seed(seed)
    torch.manual_seed(seed)
    rec = recorder(tr, episodes, film, keep, stride)
    tr.deterministic, tr.obs = deterministic, env.reset()
    tr._store_obs(tr.T + tr.H - 1, tr.obs, None)
    stage = Stage("find_eval", "policy", 0, [], {}, 0.0, 1, tr.cfg.perceive_chunk)
    for it in range(math.ceil(env.max_steps * episodes / tr.T) + 2):
        tr.collect(stage, it)
        if bool((rec.ep >= episodes).all()):
            break
    rec.close()
    return rec


def find_eval(cfg, out: Path, split: str, label: str, episodes: int, sampled_episodes: int, film: int, keep: int,
              clips: dict[str, int], seed: int = 0, failures: Path | None = None) -> dict:
    """Evaluate one split: target present / absent x mean / sampled actions; write `out`/eval_<split>.json and the
    clips (`find_clips.write_clips`) of the mean-action rollouts.

    Args:
        cfg: the run's config with `init_from` = its checkpoint. split: "train" | "heldout". label: run + checkpoint.
        episodes / sampled_episodes: episodes per world with the mean / sampled action (0: skip).
        film, keep: worlds whose first `keep` mean-action episodes are kept for clips. clips: {"<target>_<outcome>":
            count} to film, target present | absent, outcome target | other | none | fail | pick (any pick).
        failures: also write the failure records of the mean-action rollouts there (`find_failures.save_records`;
            the recorder only reads, so the episodes are those of a run without it).
    Returns:
        the written evaluation.
    """
    from tacfind.train.find_failures import FailureRecorder, save_records
    from tacfind.viz.find_clips import write_clips
    tr, names = _build(cfg, split)
    res, shown = {"conditions": {}}, []
    for action, n_ep in (("mean", episodes), ("sampled", sampled_episodes)):
        recs = {}
        for absent in (False, True):
            if not n_ep:
                continue
            rec = play(tr, action == "sampled", absent, n_ep, seed, *((film, keep) if action == "mean" else (0, 0)),
                       recorder=FailureRecorder if failures and action == "mean" else FindRecorder)
            recs[absent] = rec
            key = f"{'absent' if absent else 'present'}_{action}"
            res["conditions"][key] = condition_tables(*rec.records(), not absent, names)
            print(f"find_eval {split} {key}: {json.dumps(res['conditions'][key]['outcomes'])}", flush=True)
        if len(recs) == 2:
            res[action] = split_tables(recs[False].records(), recs[True].records(), names)
        if action == "mean" and failures and len(recs) == 2:
            save_records(recs, names, failures, split)
        if action == "mean" and clips and recs:
            shown = write_clips(tr, recs, res, clips, out, split, label, names)
    tr.close()
    res |= {"label": label, "split": split, "worlds": tr.N, "seed": seed, "clips": shown, "definitions": DEFS,
            "physics": "MuJoCo Warp" if cfg.env.sim == "warp" else f"MuJoCo {cfg.env.sim} backend",
            "episodes_per_world": {"mean": episodes, "sampled": sampled_episodes}}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"eval_{split}.json").write_text(json.dumps(res, indent=1, default=_json))
    return res


def _build(cfg, split: str) -> tuple[Trainer, dict[int, str]]:
    """The evaluation trainer (frozen run weights, clip-sized views) and {library index: object name}."""
    from tacfind.viz.find_clips import VIEW_SIZE
    from tacfind.viz.showcase import build
    tr = build(cfg, split, cfg.n_envs, {"env.objects.sets": None, "init_only": None, "heldout_probe.every": 0,
                                        "env.render.view_size": VIEW_SIZE})
    return tr, {int(j): o.family for j, o in zip(tr.env.lib_ids, tr.env.split_objects)}


def refilm(cfg, out: Path, split: str, label: str, film: int, keep: int) -> list[dict]:
    """Film the clips listed in `out`/eval_<split>.json again with the current layout, in place (file names kept).

    Replays the mean-action rollouts in the evaluation's order, the last one needed for the first `keep` episodes per
    world only. The target-present rollout runs in full when target-absent clips follow: the absent rollout starts
    from the state it left (not all of the simulator and trainer state is reset), so only then do the evaluation's
    seed, worlds and physics give the same episodes (pass the evaluation's n_envs, device and env.sim).
    Each clip's episode is found among the filmed ones by its recorded facts; the clip metadata is rewritten
    (`find_clips.clip_meta`) with `reproduced`: outcome, picked object, scene, objects touched and length all match.
    Returns:
        the new clip entries.
    """
    from tacfind.viz.find_clips import ClipWriter, film as film_clip
    path = out / f"eval_{split}.json"
    res = json.loads(path.read_text())
    tr, names = _build(cfg, split)
    writer, shown = ClipWriter(tr, names, label, split), []
    absent_clips = any(c["condition"] == "absent" for c in res["clips"])
    for absent in (False, True)[:1 + absent_clips]:
        rec = play(tr, False, absent, res["episodes_per_world"]["mean"] if absent_clips and not absent else keep,
                   res["seed"], film, keep)
        ep, _ = rec.records()
        nm = lambda j: names.get(int(j)) if int(j) >= 0 else None  # noqa: E731
        for c in (c for c in res["clips"] if (c["condition"] == "absent") == absent):
            facts = lambda r: (int(ep["outcome"][r]), nm(ep["picked"][r]), nm(ep["target"][r]),  # noqa: E731
                               [nm(j) for j in ep["scene"][r] if j >= 0], int(ep["touched"][r]))
            want = (c["outcome"], c["picked"], c["target"], c["objects"], c["touched"])
            rows = [r for r in range(len(ep["world"])) if ep["world"][r] < film and ep["ep"][r] < keep]
            same = [r for r in rows if facts(r) == want and abs(float(ep["t_end"][r]) - c["t_end"]) < 0.01]
            scene = [r for r in rows if facts(r)[2:4] == want[2:4]]  # the same scene, the episode played otherwise
            if not same + scene:
                print(f"refilm {c['file']}: episode not found, clip and entry kept", flush=True)
                shown.append(c)
                continue
            meta = film_clip(writer, rec, (same + scene)[0], ep, out, c["file"], c["why"])
            shown.append(meta | {"reproduced": bool(same)})
    writer.close()
    tr.close()
    res["clips"] = sorted(shown, key=lambda m: [c["file"] for c in res["clips"]].index(m["file"]))
    path.write_text(json.dumps(res, indent=1, default=_json))
    return res["clips"]


def _json(v):
    """JSON of numpy scalars."""
    return v.item() if isinstance(v, np.generic) else str(v)
