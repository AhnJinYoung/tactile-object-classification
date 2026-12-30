"""Touch level of the confusability analysis (`confusability.py`): what the hand feels of each object, as frozen
features of the find policy's own touches, and how separable the objects are from them.

The run's frozen actor drives standard scenes with mean actions (as in the evaluation of its errors). Every
`stride`-th step whose history window touched exactly one object (`probe_features.single_object`) is kept with z_touch,
e_touch, and the confidence logit of the window against every object of the split as the target (the matcher reads
only the touch window and the target code, so these counterfactual targets are exact). Scored per split, trained on
80 % of the worlds and tested on the other 20 %: a linear and a cosine 20-NN head on z_touch and on e_touch (the
information present in the touch features), the nearest shape code (e_touch vs z_target, the page's recognition
metric) and the confidence head (argmax over targets; per-target AUROC). Pairwise matrices say how often class i
scores above class j on windows of i (`pairwise`).
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from tacfind.train.probe_features import cap_per_class, single_object
from tacfind.train.probe_heads import auroc, choose_wd, class_metrics, fit_linear, knn_scores, linear_scores, \
    split_by_world, standardize
from tacfind.train.stages import Stage


@torch.no_grad()
def window_features(tr, w: dict, code) -> dict[str, Tensor]:
    """z_touch, e_touch (B, dim) and the confidence logits against every split object (B, n_split) of windows w."""
    m = tr.model
    z = m.touch_encoder(w["obs_hist"], w["hist_mask"])
    tokens, mask, e, _ = m.matcher.embed(z, w["touch_pts"], w["touch_mask"])
    conf = torch.stack([m.matcher.confidence(code[torch.full((len(z),), y, device=z.device)], tokens, mask)[1]
                        for y in range(len(code.z))], 1)
    return {"z_touch": z.half(), "e_touch": e.half(), "conf": conf.half()}


@torch.no_grad()
def collect(tr, samples: int, stride: int, max_iters: int) -> dict[str, Tensor]:
    """Mean-action rollouts until `samples` single-object windows are kept (or `max_iters` rollouts of T steps).

    Returns:
        one row per kept window: `window_features`, label and target (split positions), pads (pads in contact at the
        newest step), ctime (contact time of the episode so far, s), world; plus "z_lib" (n_split, dim).
    """
    code = tr.model.encode_target(tr.clouds)
    tr.deterministic, tr.obs = True, tr.env.reset()
    tr._store_obs(tr.T + tr.H - 1, tr.obs, None)
    stage = Stage("confuse", "policy", 0, [], {}, 0.0, 1, tr.cfg.perceive_chunk)
    rows, kept = [], 0
    for it in range(max_iters):
        tr.collect(stage, it)
        for t in range(0, tr.T, stride):
            for n in torch.arange(tr.N, device=tr.dev).split(tr.cfg.perceive_chunk):
                w = tr.buf.window(torch.full_like(n, t), n)
                keep = single_object(tr, t, n, w) & ~tr.buf.step["bad"][t, n]
                if not bool(keep.any()):
                    continue
                w, n = {k: v[keep] for k, v in w.items() if v is not None}, n[keep]
                rows.append(window_features(tr, w, code) | {
                    "label": tr.lib_pos[w["touched"]], "target": tr.lib_pos[w["target"]], "world": n,
                    "pads": w["touch_mask"].unflatten(1, (tr.H, 5))[:, -1].sum(1), "ctime": w["contact_s"]})
                kept += len(n)
        print(f"confuse collect {it}: kept {kept}", flush=True)
        if kept >= samples:
            break
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]} | {"z_lib": code.z}


def pairwise(scores: Tensor, y: Tensor, n_cls: int) -> Tensor:
    """(n_cls, n_cls) P[i, j] = share of the windows of class i on which class i scores above class j (ties 1/2);
    NaN for a class without windows. 1 - (P + P.T) / 2 is the pairwise confusion of i and j."""
    own = scores.gather(1, y[:, None])  # (B, 1)
    win = (own > scores).float() + 0.5 * (own == scores).float()  # (B, n_cls)
    tot = torch.zeros(n_cls, n_cls, device=y.device).index_add_(0, y, win)
    return tot / torch.bincount(y, minlength=n_cls)[:, None].float()


def head_scores(d: dict, test: Tensor, n_cls: int, seed: int) -> dict[str, Tensor]:
    """Test-window class scores (B_test, n_cls) of every head."""
    y, out = d["label"], {}
    for f in ("z_touch", "e_touch"):
        x = d[f].float()
        wd, _ = choose_wd(x[~test], y[~test], d["world"][~test], n_cls, seed)
        xt, xs = standardize(x[~test], x[test])
        out[f"{f}_linear"] = linear_scores(fit_linear(xt, y[~test], n_cls, wd), xs)
        out[f"{f}_knn"] = knn_scores(xt, y[~test], xs, n_cls, ks=(20,))[20]
    out["code"] = F.normalize(d["e_touch"][test].float(), dim=-1) @ F.normalize(d["z_lib"].float(), dim=-1).T
    out["conf"] = d["conf"][test].float()
    return out


def conf_tables(conf: Tensor, y: Tensor, n_cls: int, level: float) -> dict[str, Tensor]:
    """Confidence while touching X with target Y: mean (X, Y), share above `level` (X, Y), pairwise AUROC
    auroc[Y, X] of target Y's own windows vs X's windows (NaN on the diagonal), per-target AUROC (Y,)."""
    p = torch.sigmoid(conf.float())
    cnt = torch.bincount(y, minlength=n_cls)[:, None].float()
    mean = torch.zeros(n_cls, n_cls, device=y.device).index_add_(0, y, p) / cnt
    high = torch.zeros(n_cls, n_cls, device=y.device).index_add_(0, y, (p > level).float()) / cnt
    pair = torch.full((n_cls, n_cls), float("nan"))
    for t in range(n_cls):
        for x in range(n_cls):
            if x != t:
                m = (y == t) | (y == x)
                pair[t, x] = auroc(conf[m, t].float(), y[m] == t)
    per = torch.tensor([auroc(conf[:, t].float(), y == t) for t in range(n_cls)])
    return {"conf_mean": mean, "conf_high": high, "conf_pair_auroc": pair, "conf_auroc": per}


def score(d: dict, n_cls: int, cap: int, seed: int = 0, level: float = 0.3) -> tuple[dict, dict]:
    """Every head's metrics and pairwise matrix on the test worlds, and the confidence tables (all windows and
    the grasp windows with >= 2 pads in contact). Returns (summary json, arrays)."""
    keep = cap_per_class(d["label"], cap, seed)
    d = {k: (v[keep] if k != "z_lib" else v) for k, v in d.items()}
    test = split_by_world(d["world"], 0.2, seed)
    y = d["label"][test]
    summary, arrays = {"n": len(d["label"]), "n_test": int(test.sum()),
                       "counts": torch.bincount(d["label"], minlength=n_cls).tolist()}, {}
    for name, s in head_scores(d, test, n_cls, seed).items():
        met = class_metrics(s, y, n_cls, 5 if n_cls >= 20 else 3, confusion=True)
        arrays[f"confusion_{name}"] = torch.tensor(met.pop("confusion"))
        arrays[f"pair_{name}"] = pairwise(s, y, n_cls)
        summary[name] = met
    grasp = d["pads"] >= 2
    for tag, m in (("all", torch.ones_like(grasp)), ("grasp", grasp)):
        arrays |= {f"{k}_{tag}": v for k, v in conf_tables(d["conf"][m], d["label"][m], n_cls, level).items()}
        summary[f"conf_auroc_{tag}"] = arrays[f"conf_auroc_{tag}"].tolist()
        summary[f"n_{tag}"] = int(m.sum())
    return summary, {k: v.numpy() for k, v in arrays.items()}
