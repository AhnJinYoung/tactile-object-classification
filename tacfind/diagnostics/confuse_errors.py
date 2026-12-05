"""Link of the confusability pair tables (`confuse_pairs.py`) to the find policy's picking errors (numpy, CPU).

Every wrong pick (target present, another object held to the end) and false pick (target absent, an object held)
has a pair (target Y, picked X). Classes: (i) inherently ambiguous: Y and X have nearly the same felt shape (Chamfer
distance of the collision-hull clouds after the best rigid alignment below `delta`, mm); (ii) separable in geometry
and in the touch probe (the best probe head on the frozen touch features confuses the pair in at most `probe_ok` of
its 1.5 s windows) but picked anyway, i.e. a matcher / confidence / actor error; (iii) the rest (separable in
geometry, but the touch features already confuse the pair).
"""

import numpy as np

from tacfind.diagnostics.confuse_pairs import spearman

PROBE_HEADS = ("z_touch_linear", "z_touch_knn", "e_touch_linear", "e_touch_knn")
DISTANCES = {"felt_aligned": "felt shape, aligned Chamfer (mm)", "vis_aligned": "scan cloud, aligned Chamfer (mm)",
             "vis_shape": "scale-free shape distance (% RMS radius)", "d_extent_max": "size gap, largest (mm)",
             "d_extent_mid": "middle-extent gap (mm)", "latent_cos": "shape-code cosine",
             "token_dist": "token distance", "probe_confuse": "touch-probe confusion (best head)",
             "confuse_code": "nearest-code confusion", "conf_mean_grasp": "confidence holding X for target Y"}


def probe_confuse(sd: dict) -> np.ndarray:
    """(n, n) pairwise confusion of the best touch-probe head of each pair (the information in the features)."""
    return np.min([sd[f"confuse_{h}"] for h in PROBE_HEADS], 0)


def pair_value(sd: dict, key: str) -> np.ndarray:
    """(n, n) value[Y, X] of a pair quantity (target Y, other X)."""
    if key == "probe_confuse":
        return probe_confuse(sd)
    if key == "conf_mean_grasp":
        return sd["conf_mean_grasp"].T  # stored as (touched X, target Y)
    return sd[key]


def classify_errors(sd: dict, delta: float, probe_ok: float) -> dict:
    """Error counts per class (i) / (ii) / (iii) of the present (wrong picks) and absent (false picks) scenes."""
    geo, probe = sd["felt_aligned"], probe_confuse(sd)
    cls = np.where(geo < delta, 0, np.where(probe <= probe_ok, 1, 2))
    out = {}
    for cond in ("present", "absent"):
        p = sd[f"picks_{cond}"]
        k = [float(p[cls == c].sum()) for c in range(3)]
        out[cond] = {"i": k[0], "ii": k[1], "iii": k[2], "episodes": int(len(sd["rec"][cond]["ep"]["outcome"]))}
    return out


def ceilings(sd: dict, cls: dict) -> dict:
    """Present success, absent rejection and pooled accuracy of v15, and if the class-(ii) errors were fixed.

    Assumptions: a fixed false pick (target absent) becomes a correct rejection; a fixed wrong pick becomes a target
    pick with probability q = 1 (upper), q = the success rate of the present episodes that contain a voluntary
    distractor release (middle), or q = 0 (it becomes a no-pick; lower).
    """
    rec = sd["rec"]
    ep_p, ep_a = rec["present"]["ep"], rec["absent"]["ep"]
    n_p, n_a = len(ep_p["outcome"]), len(ep_a["outcome"])
    succ, rej = (ep_p["outcome"] == 0).mean(), (ep_a["outcome"] == 2).mean()
    car = rec["present"]["carry"]
    rel = car["world"][~car["accepted"] & ~car["unresolved"] & ~car["is_target"]] * 10 ** 6 + \
        car["ep"][~car["accepted"] & ~car["unresolved"] & ~car["is_target"]]
    after = np.isin(ep_p["world"] * 10 ** 6 + ep_p["ep"], rel)
    q_mid = float((ep_p["outcome"][after] == 0).mean())
    fix_p, fix_a = cls["present"]["ii"] / n_p, cls["absent"]["ii"] / n_a
    out = {"v15": {"success": succ, "rejection": rej, "accuracy": (succ + rej) / 2}, "q_after_release": q_mid}
    for tag, q in (("upper", 1.0), ("middle", q_mid), ("lower", 0.0)):
        s, r = succ + q * fix_p, rej + fix_a
        out[f"fix_ii_{tag}"] = {"success": s, "rejection": r, "accuracy": (s + r) / 2}
    return out


def lookalike_flags(sd: dict, ep: dict, delta: float) -> np.ndarray:
    """(episodes,) number of look-alikes of the target (felt aligned Chamfer < delta) on the table."""
    pos = np.full(sd["ids"].max() + 1, -1)
    pos[sd["ids"]] = np.arange(len(sd["ids"]))
    close = sd["felt_aligned"] < delta
    np.fill_diagonal(close, False)
    y, scene = pos[ep["target"]], np.where(ep["scene"] >= 0, pos[ep["scene"].clip(0)], -1)
    return ((scene >= 0) & close[y[:, None], scene.clip(0)] & (scene != y[:, None])).sum(1)


def lookalikes(sd: dict, delta: float) -> dict:
    """v15 with vs without a look-alike (felt aligned Chamfer to the target < delta) on the table, and the ceiling a
    perfect shape-only policy has: in a present scene with m look-alikes it finds the target with chance 1 / (1 + m);
    an absent scene with a look-alike feels like a present one (counted as a false pick)."""
    out = {}
    for cond in ("present", "absent"):
        ep = sd["rec"][cond]["ep"]
        m = lookalike_flags(sd, ep, delta)
        o = ep["outcome"]
        rows = {}
        for tag, mask in (("with", m > 0), ("without", m == 0)):
            picks = ((o == 0) | (o == 1))[mask].sum()
            rows[tag] = {"episodes": int(mask.sum()), "success": float((o[mask] == 0).mean()) if mask.any() else None,
                         "pick_precision": float((o[mask] == 0).sum() / picks) if picks else None,
                         "false_pick": float((o[mask] == 1).mean()) if mask.any() else None}
        rows["ceiling"] = float(np.mean(1 / (1 + m))) if cond == "present" else float((m == 0).mean())
        out[cond] = rows
    return out


def error_vs_distance(sd: dict, min_exposed: int = 20, bins: int = 5) -> dict:
    """Per distance: Spearman of the per-pair error rate (pooled present + absent picks / exposures, pairs with at
    least `min_exposed` exposures) with the distance, and the pooled error rate in quantile bins of the distance."""
    picks = sd["picks_present"] + sd["picks_absent"]
    exposed = sd["exposed_present"] + sd["exposed_absent"]
    off = ~np.eye(len(picks), dtype=bool) & (exposed >= min_exposed)
    rate = picks[off] / exposed[off]
    out = {}
    for key in DISTANCES:
        v = pair_value(sd, key)[off]
        ok = np.isfinite(v)
        edges = np.unique(np.quantile(v[ok], np.linspace(0, 1, bins + 1)))
        b = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)
        out[key] = {"spearman": spearman(v, rate), "edges": edges.tolist(),
                    "binned_rate": [float(picks[off][ok & (b == i)].sum() / max(exposed[off][ok & (b == i)].sum(), 1))
                                    for i in range(len(edges) - 1)], "pairs": int(ok.sum())}
    return out


def top_pairs(sd: dict, n: int = 12) -> list[dict]:
    """The n (target, picked) pairs with the most errors, with every distance side by side."""
    picks = sd["picks_present"] + sd["picks_absent"]
    exposed = sd["exposed_present"] + sd["exposed_absent"]
    order = np.argsort(picks, axis=None)[::-1][:n]
    rows = []
    for y, x in zip(*np.unravel_index(order, picks.shape)):
        rows.append({"target": sd["names"][y], "picked": sd["names"][x], "errors": int(picks[y, x]),
                     "wrong": int(sd["picks_present"][y, x]), "false": int(sd["picks_absent"][y, x]),
                     "rate": float(picks[y, x] / max(exposed[y, x], 1)),
                     **{k: float(pair_value(sd, k)[y, x]) for k in DISTANCES}})
    return rows
