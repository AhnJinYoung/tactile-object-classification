"""Frozen-representation probe (`scripts/evaluate.py --probe`): how well a linear head and a k-NN head name the touched
object, and tell target from distractor, from the frozen features of trained perception runs.

The first run's frozen actor drives standard 3-8-object scenes with sampled actions, as in training, on the training
or the zero-shot objects (`collect`). Every `stride`-th control step whose 1.5 s history window touched exactly one
object (all valid pad contacts of the window on it, and a contact at the newest step) is kept, with these features of
the window: z_touch (frozen touch encoder; checked identical over the runs), each run's e_touch and z_diff and
confidence logit, e_touch of the same matcher architecture with random weights, and a small hand-crafted `raw`
summary. The heads (`probe_heads.py`) are then trained on 80 % of the worlds and scored on the other 20 % (`score`).
"""

import json
import math
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from tacfind.envs.bin_env import GROUP_SIZES
from tacfind.networks.model import TacFind
from tacfind.train.probe_heads import auroc, probe, split_by_world
from tacfind.train.stages import Stage
from tacfind.train.trainer import Trainer, load_checkpoint

SPLITS = ("train", "heldout")


def raw_features(w: dict, hand: slice) -> Tensor:
    """Hand-crafted summary of a history window: per pad the mean and the max contact force (N) and the share of
    steps in contact (15), and the mean and standard deviation of the 22 hand joint angles (normalised observation)
    over the window's valid steps (44). Returns (B, 59)."""
    valid = w["hist_mask"].float()  # (B, H)
    n = valid.sum(1, keepdim=True).clamp(min=1)
    force = w["touch_pts"].unflatten(1, (valid.shape[1], 5))[..., 6]  # (B, H, 5), 0 without contact
    contact = w["touch_mask"].unflatten(1, (valid.shape[1], 5)).float()
    q = w["obs_hist"][..., hand]  # (B, H, 22), zero on masked steps
    mean = q.sum(1) / n
    std = ((q - mean[:, None]).square() * valid[..., None]).sum(1).div(n).sqrt()
    return torch.cat([force.sum(1) / n, force.amax(1), contact.sum(1) / n, mean, std], 1)


def single_object(tr: Trainer, t: int, n: Tensor, w: dict) -> Tensor:
    """(B,) bool: every valid pad contact of the window lies on one object and the newest step has a contact."""
    pos = t + torch.arange(tr.H, device=tr.dev)[None]  # (1, H) buffer positions of the window
    obj = tr.buf.pos["obj"][pos, n[:, None]].flatten(1)  # (B, H*5) library index, -1 = none
    valid = w["touch_mask"] & (obj >= 0)
    hi, lo = obj.masked_fill(~valid, -1).amax(1), obj.masked_fill(~valid, 1 << 30).amin(1)
    return valid.unflatten(1, (tr.H, 5))[:, -1].any(1) & (hi == lo)


@torch.no_grad()
def features(tr: Trainer, models: dict[str, TacFind], randoms: dict, codes: dict, w: dict, hand: slice) -> dict:
    """Probe features of kept windows `w` (B rows): z_touch, raw, and per run e_touch, z_diff, conf_logit and
    e_touch_random (float16 except the logits)."""
    z = tr.model.touch_encoder(w["obs_hist"], w["hist_mask"])
    out = {"z_touch": z.half(), "raw": raw_features(w, hand).half()}
    for v, model in models.items():
        m = model.matcher(z, w["touch_pts"], w["touch_mask"], codes[v][tr.lib_pos[w["target"]]])
        rand = randoms[v].embed(z, w["touch_pts"], w["touch_mask"])[2]
        out |= {f"e_touch:{v}": m["e_touch"].half(), f"z_diff:{v}": m["z_diff"].half(),
                f"conf_logit:{v}": m["conf_logit"], f"e_touch_random:{v}": rand.half()}
    return out


@torch.no_grad()
def collect(tr: Trainer, models: dict[str, TacFind], randoms: dict, samples: int, stride: int, max_iters: int) -> dict:
    """Roll out the frozen actor (sampled actions) from a fresh reset until `samples` steps are kept (or `max_iters`
    rollouts), keeping every `stride`-th step's window that touched one object.

    Returns:
        dict of device tensors with one row per kept step: the `features`, label (split library position of the
        touched object), target (position of the target), is_target, b (coverage label), ctime (s), world, episode
        (per world, counted from 0); and "iters", "windows" (windows looked at) as ints.
    """
    hand_at = list(tr.cfg.env.obs_groups).index("hand_q")
    hand = slice(sum(GROUP_SIZES[g] for g in tr.cfg.env.obs_groups[:hand_at]), None)
    hand = slice(hand.start, hand.start + GROUP_SIZES["hand_q"])
    codes = {v: m.encode_target(tr.clouds) for v, m in models.items()}
    tr.deterministic, tr.obs = False, tr.env.reset()
    tr._store_obs(tr.T + tr.H - 1, tr.obs, None)
    stage = Stage("probe", "policy", 0, [], {}, 0.0, 1, tr.cfg.perceive_chunk)
    episode, rows, kept, seen = torch.zeros(tr.N, dtype=torch.long, device=tr.dev), [], 0, 0
    for it in range(max_iters):
        tr.collect(stage, it)
        done = tr.buf.step["done"].long()  # (T, N)
        ep_at = episode + done.cumsum(0) - done  # episode of each step's observation
        for t in range(0, tr.T, stride):
            for n in torch.arange(tr.N, device=tr.dev).split(tr.cfg.perceive_chunk):
                w = tr.buf.window(torch.full_like(n, t), n)
                keep = single_object(tr, t, n, w) & ~tr.buf.step["bad"][t, n]
                seen += len(n)
                if not bool(keep.any()):
                    continue
                w, n = {k: v[keep] for k, v in w.items() if v is not None}, n[keep]
                label, target = tr.lib_pos[w["touched"]], tr.lib_pos[w["target"]]
                rows.append(features(tr, models, randoms, codes, w, hand) | {
                    "label": label, "target": target, "is_target": label == target, "b": w["conf_gt"],
                    "ctime": w["contact_s"], "world": n, "episode": ep_at[t, n]})
                kept += len(n)
        episode += done.sum(0)
        print(f"probe collect {it}: kept {kept} of {seen} windows", flush=True)
        if kept >= samples:
            break
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]} | {"iters": it + 1, "windows": seen}


def cap_per_class(y: Tensor, cap: int, seed: int) -> Tensor:
    """(B,) bool: at most `cap` random samples of every class y kept."""
    key = torch.rand(len(y), generator=torch.Generator().manual_seed(seed)).to(y.device)
    order = torch.argsort(y * 2 + key)  # by class, random within a class (key < 1)
    ys = y[order]
    start = torch.searchsorted(ys, ys, right=False)  # first index of each sample's class in sorted order
    rank = torch.empty_like(y)
    rank[order] = torch.arange(len(y), device=y.device) - start
    return rank < cap


def score(d: dict, n_cls: int, names: list[str], runs: list[str], seed: int) -> dict:
    """T1 (object identity) and T2 (target vs distractor) of every feature on one split's collected data `d`."""
    test = split_by_world(d["world"], 0.2, seed)
    feats = ["z_touch", *[f"{k}:{v}" for k in ("e_touch", "z_diff", "e_touch_random") for v in runs], "raw"]
    t1 = {f: probe(d[f], d["label"], d["world"], test, n_cls, seed, d["ctime"]) for f in feats}
    best = max(feats, key=lambda f: t1[f]["linear"]["top1"])
    t1[best] = probe(d[best], d["label"], d["world"], test, n_cls, seed, d["ctime"], confusion=True)
    shuffled = d["label"][torch.randperm(len(d["label"]), generator=torch.Generator().manual_seed(seed)).to(
        d["label"].device)]
    sanity = probe(d["z_touch"], shuffled, d["world"], test, n_cls, seed)
    pos = d["is_target"].long()
    t2 = {f: probe(d[f], pos, d["world"], test, 2, seed) for f in feats if not f.startswith("e_touch_random")}
    counts = torch.bincount(d["label"], minlength=n_cls)
    return {"objects": names, "counts": counts.tolist(), "n": len(d["label"]), "n_test": int(test.sum()),
            "worlds": int(d["world"].unique().numel()), "test_worlds": int(d["world"][test].unique().numel()),
            "episodes": int((d["world"] * 100000 + d["episode"]).unique().numel()),
            "chance": {"uniform": 1 / n_cls, "majority": (torch.bincount(d["label"][test], minlength=n_cls).max()
                                                          / test.sum()).item()},
            "target_share": d["is_target"][test].float().mean().item(), "best": best, "t1": t1, "t2": t2,
            "conf_head": {v: auroc(d[f"conf_logit:{v}"][test], d["is_target"][test]) for v in runs},
            "sanity_shuffled": {"linear_top1": sanity["linear"]["top1"], "knn_top1": sanity["knn"]["k20"]["top1"]}}


def frozen_models(tr: Trainer, others: list[Path], seed: int) -> tuple[dict[str, TacFind], dict]:
    """The trainer's model and the other runs' models (same frozen touch encoder and actor, asserted), keyed by
    version, and per version its matcher architecture with random weights (seeded)."""
    v0 = tr.cfg.get("version", "run")
    cfgs, models, ref = {v0: tr.cfg}, {v0: tr.model}, tr.model.state_dict()
    for run in others:
        cfg = OmegaConf.load(run / "config.yaml")
        m = TacFind(cfg, tr.env.spec).to(tr.dev)
        m.load_state_dict(load_checkpoint(run, tr.dev)["model"])
        shared = [k for k in m.state_dict() if k.startswith(("touch_encoder.", "policy."))]
        assert all(torch.equal(m.state_dict()[k], ref[k]) for k in shared), f"{run.name}: other touch encoder / actor"
        v = cfg.get("version", run.name)
        cfgs[v], models[v] = cfg, m.eval().requires_grad_(False)
    randoms = {}
    for v, cfg in cfgs.items():
        torch.manual_seed(seed)
        randoms[v] = instantiate(cfg.matcher).to(tr.dev).eval().requires_grad_(False)
    return models, randoms


def run_probe(cfg: DictConfig, others: list[Path], out: Path, n_worlds: int, samples: int, stride: int, cap: int,
              label: str, seed: int = 0, max_episodes: int = 8) -> dict:
    """Collect and score both splits; write `out`/probe.json and the figures (`tacfind.report.probe`).

    Args:
        cfg: the acting run's config (its checkpoint in `init_from`). others: further run directories whose matchers
            read the same windows. n_worlds: worlds per split. samples: kept steps to collect per split (stops
            earlier after `max_episodes` x the episode length). stride: control steps between kept steps.
        cap: most steps kept per object. label: what was probed, for the page.
    """
    from tacfind.report.probe import probe_figures
    from tacfind.viz.showcase import build  # trainer setup without a run directory, every world at t = 0
    result = {"label": label, "settings": {"worlds": n_worlds, "samples": samples, "stride": stride, "cap": cap,
                                           "test_frac": 0.2, "val_frac": 0.2, "seed": seed, "knn": "cosine on "
                                           "standardised features, similarity-weighted vote", "actions": "sampled"}}
    for split in SPLITS:
        tr = build(cfg, split, n_worlds, {"env.objects.sets": None, "init_only": None, "heldout_probe.every": 0})
        models, randoms = frozen_models(tr, others, seed)
        d = collect(tr, models, randoms, samples, stride, math.ceil(max_episodes * tr.env.max_steps / tr.T))
        keep = cap_per_class(d["label"], cap, seed)
        info = {"iters": d.pop("iters"), "windows": d.pop("windows"), "kept_before_cap": len(keep)}
        d = {k: v[keep] for k, v in d.items()}
        names = [o.family for o in tr.env.split_objects]
        result[split] = score(d, len(names), names, list(models), seed) | info
        best = result[split]["best"]
        print(f"probe {split}: best feature {best}, linear top-1 {result[split]['t1'][best]['linear']['top1']:.3f}",
              flush=True)
        tr.close()
        del d, models, randoms, tr
        torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(result, indent=1))
    probe_figures(result, out / "figures")
    return result
