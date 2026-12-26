"""Perception trace of single episodes (`scripts/evaluate.py --trace`): how one touch episode flows through the
networks, for the report's "How a touch becomes a confidence" block (`tacfind/report/trace.py`, `trace.js`).

The run's frozen actor plays the first episode of every world in the standard 3-8-object scenes (mean action). After
each rollout of `Trainer.collect`, every world's history window of every step goes through the touch encoder and the
matcher with all intermediates kept (`matcher_trace`). Then one typical episode per kind is chosen (`pick`): the hand
lifts the target, or it lifts a distractor; each is written as a multi-view clip plus one JSON of per-step values
(`tacfind/viz/trace_export.py`). Not part of training; runs on the CPU backend.
"""

import math
from pathlib import Path

import torch
from torch import Tensor

from tacfind.networks.model import TacFind
from tacfind.networks.target_encoder import TargetCode
from tacfind.train.stages import Stage
from tacfind.train.trainer import Trainer

KINDS = ("target", "distractor")  # which object the episode's successful lift held
HOLD_STEPS = 10  # last steps of an episode averaged for its "b_hat at the hold" (0.5 s at 20 Hz)


@torch.no_grad()
def matcher_trace(model: TacFind, z_touch: Tensor, touch_pts: Tensor, touch_mask: Tensor, target: TargetCode) -> dict:
    """The matcher's forward pass with every intermediate kept (same operations as `CrossModalMatcher.forward`).

    Args:
        model: the network aggregate. z_touch: (B, C) touch embedding. touch_pts: (B, L, 8), touch_mask: (B, L) the
            window's contact points (read only by a point tokenizer). target: TargetCode with B rows (M tokens).
    Returns:
        dict of tokens (B, T, C) touch tokens, token_mask (B, T), e_touch (B, C), attn (B, M, T) cross-attention
        weight of each target token over the touch tokens (mean over the weight groups; rows sum to 1), explained
        (B, M) norm of what the touch explains of each target token, residual (B, M) norm of target token minus
        explained, contrib (B, M) each target token's additive share of the confidence logit (logit = head bias +
        sum over tokens), z_diff (B, C), conf_logit (B,).
    """
    tokens, mask, e_touch, _ = model.matcher.embed(z_touch, touch_pts, touch_mask)
    conf = model.matcher.confidence
    cross, t, kv = conf.cross, conf.norm_target(target.tokens), conf.norm_touch(tokens)
    logits = cross.gamma(cross.phi(t)[:, :, None] - cross.psi(kv)[:, None])  # (B, M, T, G); no positional term
    valid = mask[:, None, :, None]
    w = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(2) * valid
    explained = cross(t, kv, kv_mask=mask)  # (B, M, C)
    feats = conf.diff(torch.cat([t, explained, t - explained], -1))  # (B, M, C); z_diff is their mean
    z_diff = feats.mean(1)
    return dict(tokens=tokens, token_mask=mask, e_touch=e_touch, attn=w.mean(-1), explained=explained.norm(dim=-1),
                residual=(t - explained).norm(dim=-1), contrib=feats @ conf.head.weight[0] / feats.shape[1],
                z_diff=z_diff, conf_logit=conf.head(z_diff)[:, 0])


class StepLog:
    """Wraps `env.step`: per control step, every world's display state (after the step) and its episode-end flags."""

    def __init__(self, env):
        self.env, self.step, self.rows = env, env.step, []
        env.step = self

    def __call__(self, action: Tensor):
        obs, reward, done, info = self.step(action)
        e = self.env
        row = {"qpos": e.sim.qpos, "tcp": e.sim.site_xpos[:, e.tcp_site], "pts": e.reading["point_base"],
               "pts_valid": e.reading["valid"], "table_dz": e.robot_state, "done": done,
               "success": info["success"], "lifted": info["lifted"]}
        self.rows.append({k: v.detach().cpu().clone() for k, v in row.items()})
        return obs, reward, done, info

    def close(self) -> None:
        """Unwrap `env.step`."""
        self.env.step = self.step


@torch.no_grad()
def window_trace(tr: Trainer, t: int, code: TargetCode) -> dict:
    """Every world's window at rollout step t (t = 1..T: the observation after step t - 1) through the networks.

    Returns:
        dict of CPU tensors with N rows: `matcher_trace` outputs (large ones in half precision), z_touch, b_hat,
        label b, touched / target library index, scene (N, K) library index (-1 empty), sim (N, K) cosine of e_touch
        with each scene object's z_target, sim_lib (N, n_lib) cosine with every object of the split's library (row
        order of `code`; the best guess among the library is its argmax), and the pads now: pad_valid (N, 5),
        pad_force (N, 5) N, pad_pos (N, 5, 3) m in the base frame.
    """
    n = torch.arange(tr.N, device=tr.dev)
    w = tr.buf.window(torch.full_like(n, t), n)
    z = tr.model.touch_encoder(w["obs_hist"], w["hist_mask"])
    m = matcher_trace(tr.model, z, w["touch_pts"], w["touch_mask"], code[tr.lib_pos[w["target"]]])
    e = torch.nn.functional.normalize(m.pop("e_touch"), dim=-1)
    sim = e @ torch.nn.functional.normalize(code.z, dim=-1).T  # (N, library of the split)
    scene = w["scene"]
    pads = w["touch_pts"].unflatten(1, (tr.H, 5))[:, -1]  # (N, 5, 8) the window's newest step
    out = {k: v.half() for k, v in m.items() if k not in ("token_mask", "conf_logit")}
    out |= {"z_touch": z.half(), "b_hat": torch.sigmoid(m["conf_logit"]), "b": w["conf_gt"], "touched": w["touched"],
            "target": w["target"], "scene": scene, "sim": torch.where(scene >= 0, sim.gather(
                1, tr.lib_pos[scene.clamp(min=0)].clamp(min=0)), float("nan")),  # empty slot: any column, masked
            "sim_lib": sim, "pad_valid": w["touch_mask"].unflatten(1, (tr.H, 5))[:, -1], "pad_force": pads[..., 6],
            "pad_pos": pads[..., :3]}
    return {k: v.detach().cpu() for k, v in out.items()}


def record(tr: Trainer) -> tuple[list[dict], StepLog, TargetCode]:
    """Play until every world finished its first episode (mean action, from a fresh reset); trace every step.

    Returns:
        (per step: `window_trace` of all worlds, the step log (same indexing), the library's TargetCode).
    """
    model, env = tr.model, tr.env
    model.set_trainable([])
    code = model.encode_target(tr.clouds)  # unrotated library clouds, as in the rollouts
    log, steps = StepLog(env), []
    tr.deterministic, tr.obs = True, env.reset()
    tr._store_obs(tr.T + tr.H - 1, tr.obs, None)
    stage = Stage("trace", "policy", 0, [], {}, 0.0, 1, tr.cfg.perceive_chunk)
    for it in range(math.ceil(env.max_steps / tr.T) + 1):
        tr.collect(stage, it)
        steps += [window_trace(tr, t, code) for t in range(1, tr.T + 1)]
        if bool(torch.stack([r["done"] for r in log.rows]).any(0).all()):
            break
    log.close()
    return steps, log, code


def episodes(steps: list[dict], log: StepLog) -> list[dict]:
    """The first episode of every world that ended in a lift: world, its steps (0 .. end - 1), kind, objects.

    A lift of the target is kind "target", of another scene object "distractor" (b stays 0 there by construction of
    the coverage label, unless the target was also touched)."""
    done = torch.stack([r["done"] for r in log.rows])  # (S, N)
    out = []
    for w in range(done.shape[1]):
        ends = done[:, w].nonzero()[:, 0]
        if not len(ends) or int(ends[0]) < HOLD_STEPS or not bool(log.rows[int(ends[0])]["success"][w]):
            continue
        end, first = int(ends[0]), steps[0]
        lifted, target = int(log.rows[end]["lifted"][w]), int(first["target"][w])
        slots = [int(o) for o in first["scene"][w]]
        b_hat = torch.stack([s["b_hat"][w] for s in steps[:end]])
        out.append({"world": w, "end": end, "kind": KINDS[lifted != target], "lifted": lifted, "target": target,
                    "slots": slots, "scene": [o for o in slots if o >= 0],
                    "hold_b_hat": float(b_hat[-HOLD_STEPS:].mean()), "b_max": max(float(s["b"][w]) for s in steps[:end])})
    return out


def pick(eps: list[dict], kind: str) -> tuple[dict | None, dict]:
    """The typical episode of a kind: among lifts of that kind in scenes of at least 3 objects (for distractor
    lifts also: the target never touched, b = 0 throughout), the one whose b_hat at the hold is closest to the median.

    Returns:
        (the episode or None, stats {"n", "median", "q25", "q75"} of b_hat at the hold over the candidates).
    """
    cand = [e for e in eps if e["kind"] == kind and len(e["scene"]) >= 3 and (kind == "target" or e["b_max"] == 0)]
    if not cand:
        return None, {"n": 0}
    hold = torch.tensor([e["hold_b_hat"] for e in cand])
    med = float(hold.median())
    q = [float(v) for v in hold.quantile(torch.tensor([0.25, 0.75]))]
    return min(cand, key=lambda e: abs(e["hold_b_hat"] - med)), {"n": len(cand), "median": med, "q25": q[0],
                                                                  "q75": q[1]}


def trace(cfg, out: Path, split: str, label: str, n_worlds: int) -> list[dict]:
    """Record `n_worlds` first episodes on `split` and write one typical target lift and one typical distractor lift
    (`trace_export.write_episode`: <split>_<kind>.json / .mp4 in `out`) plus `out`/trace_<split>.json (what was chosen
    and why). Returns the written episodes' headers."""
    from tacfind.viz.showcase import build  # the showcase's trainer setup: normal starts, every world at t = 0
    from tacfind.viz.trace_export import write_episode, write_index
    tr = build(cfg, split, n_worlds, {"env.objects.sets": None, "init_only": None,
                                                  "heldout_probe.every": 0, "env.render.view_size": [400, 300]})
    steps, log, code = record(tr)
    eps = episodes(steps, log)
    heads = []
    for kind in KINDS:
        ep, stats = pick(eps, kind)
        print(f"trace {split} {kind}: {stats}", flush=True)
        if ep is not None:
            heads.append(write_episode(tr, steps, log, code, ep, stats, out, split, label))
    write_index(out, split, heads, eps, len(log.rows[0]["done"]))
    tr.close()
    return heads
