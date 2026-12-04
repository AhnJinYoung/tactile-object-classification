"""Tables of the target-finding evaluation (`find_eval.py`) from its per-episode and per-carry records (numpy, CPU).

Episode records ("outcome": 0 target picked, 1 another object picked, 2 no pick by the time limit, 3 other failure)
and carry records (a "decision": an object carried off the table is accepted = held to the end of the episode, or
rejected = released) become: outcome rates with 95 % Wilson intervals, search behaviour, the episode-level detection
table (target on the table or not), decision-level confusion tables, the pure confidence-threshold rule, per-object
success and, for scenes without the target, what was picked instead. Every table carries its definition.
"""

from collections import Counter

import numpy as np

Z95 = 1.959964
DEFS = {
    "detection": "Episode level, target-present and target-absent scenes pooled (same number of each). Positive = "
                 "the target is on the table. TP = the target picked; FN = target present but not picked (another "
                 "object picked, no pick, or another failure); FP = an object picked in a target-absent scene; TN = "
                 "no object picked in a target-absent scene.",
    "decisions": "Decision level, one row per carry (an object lifted off the table): accepted = held to the end of "
                 "the episode (the pick), rejected = released. Positive = the carried object is the target. TP = "
                 "target accepted, FP = other object accepted, FN = target released, TN = other object released. "
                 "Carries cut off by the episode end (time limit or failure) are left out and counted as unresolved.",
    "threshold": "The same carries, decided by the actor's confidence alone: accept when the confidence >= the "
                 "threshold, read when the lift starts or 1 s into the carry (at the release if shorter); best-F1 "
                 "threshold over the carries of both scene types, and the fixed threshold 0.2.",
    "absent": "Target-absent scenes: the target encoder is given a split object that is not on the table. Rank 1 = "
              "the picked object is the scene object most similar to the absent target, by (shape) the cosine "
              "between the two objects' shape codes z_target (a proxy for shape similarity), by (touch) the mean "
              "cosine between the touch embedding e_touch while touching the object and the absent target's "
              "z_target, by (confidence) the mean confidence while touching it. Chance = mean of 1 / candidates "
              "(scene objects for shape; touched objects for touch and confidence).",
}


def rate(k: int, n: int) -> dict:
    """{"k", "n", "rate", "ci": 95 % Wilson interval} of k successes in n trials."""
    if not n:
        return {"k": int(k), "n": 0, "rate": None, "ci": None}
    p, z2 = k / n, Z95 ** 2
    mid, half = (p + z2 / (2 * n)) / (1 + z2 / n), Z95 * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return {"k": int(k), "n": int(n), "rate": p, "ci": [max(0.0, mid - half), min(1.0, mid + half)]}


def confusion(tp: int, fp: int, fn: int, tn: int) -> dict:
    """Counts with precision, recall, F1 and accuracy (None when undefined)."""
    div = lambda a, b: a / b if b else None  # noqa: E731
    p, r = div(tp, tp + fp), div(tp, tp + fn)
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "precision": p, "recall": r,
            "f1": div(2 * p * r, p + r) if p is not None and r is not None else None,
            "accuracy": div(tp + tn, tp + fp + fn + tn)}


def decisions(ev: dict) -> dict:
    """Confusion of the actor's accept / reject decisions over carries (unresolved ones counted, left out)."""
    if not ev:
        return confusion(0, 0, 0, 0) | {"unresolved": 0}
    ok, acc, tgt = ~ev["unresolved"], ev["accepted"], ev["is_target"]
    return confusion(*(int((ok & a & b).sum()) for a, b in ((acc, tgt), (acc, ~tgt), (~acc, tgt), (~acc, ~tgt)))) | {
        "unresolved": int(ev["unresolved"].sum())}


def outcomes(ep: dict, present: bool) -> dict:
    """Outcome rates of one condition; failures split by type."""
    n, o = len(ep["outcome"]), ep["outcome"]
    keys = ("correct_pick", "wrong_pick", "no_pick", "other") if present else (None, "false_pick", "no_pick", "other")
    out = {k: rate(int((o == i).sum()), n) for i, k in enumerate(keys) if k}
    fails = ep["fail"][o == 3]
    out["other_types"] = {k: int((fails == i).sum()) for i, k in enumerate(("wedge", "physics", "force"))}
    if present:
        picks = int((o <= 1).sum())
        out["pick_precision"] = rate(int((o == 0).sum()), picks)
        out["chance_precision"] = float(np.mean(1.0 / (ep["scene"] >= 0).sum(1)))
    return out


def search(ep: dict, present: bool) -> dict:
    """Search behaviour: objects touched / lifted, carries, time to pick, target never touched, last contact, and the
    contact share per 5 s of the episodes without a pick (does the hand keep searching?)."""
    o, med = ep["outcome"], lambda x: float(np.median(x)) if len(x) else None  # noqa: E731
    picked, none = o <= 1, o == 2
    out = {"touched": float(ep["touched"].mean()), "lifted": float(ep["lifted"].mean()),
           "carries": float(ep["carries"].mean()), "time_to_pick_median": med(ep["t_end"][picked]),
           "time_to_pick_mean": float(ep["t_end"][picked].mean()) if picked.any() else None,
           "last_contact_median": med(ep["last_contact"][ep["last_contact"] > 0]),
           "no_pick": {"n": int(none.sum()), "touched": float(ep["touched"][none].mean()) if none.any() else None,
                       "last_contact_median": med(ep["last_contact"][none]),
                       "contact_last_5s": rate(int((ep["bins"][none, 3] > 0).sum()), int(none.sum())),
                       "contact_share_per_5s": ep["bins"][none].mean(0).tolist() if none.any() else None}}
    if present:
        out["target_never_touched"] = rate(int((~ep["target_touched"]).sum()), len(o))
    return out


def ranks(values: np.ndarray, slot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank (1 = highest) of each row's entry `slot` among its non-NaN values, and the candidates per row (0 when
    the entry itself is NaN)."""
    v = np.where(np.isnan(values), -np.inf, values)
    mine = values[np.arange(len(v)), slot]
    return 1 + (v > mine[:, None]).sum(1), (~np.isnan(values)).sum(1) * ~np.isnan(mine)


def absent_detail(ep: dict, names: dict[int, str]) -> dict:
    """What a target-absent scene's false pick was: its similarity rank among the scene objects, the confidence at
    the pick, and the most common (absent target -> picked object) pairs."""
    fp = ep["outcome"] == 1
    out = {"false_picks": int(fp.sum())}
    if not fp.any():
        return out
    slot = ep["picked_slot"][fp]
    for key, col in (("shape", "shape"), ("touch", "sim"), ("confidence", "conf_obj")):
        r, cand = ranks(ep[col][fp], slot)
        ok = cand > 0
        out[f"most_similar_{key}"] = rate(int((r[ok] == 1).sum()), int(ok.sum())) | {
            "chance": float(np.mean(1.0 / cand[ok])), "mean_rank": float(r[ok].mean()),
            "mean_candidates": float(cand[ok].mean())}
    out["conf_at_pick"] = {"mean": float(ep["conf_end"][fp].mean()), "median": float(np.median(ep["conf_end"][fp]))}
    pairs = Counter(zip(ep["target"][fp].tolist(), ep["picked"][fp].tolist()))
    out["top_pairs"] = [{"absent": names.get(a, str(a)), "picked": names.get(b, str(b)), "count": c,
                         "share": c / int(fp.sum())} for (a, b), c in pairs.most_common(8)]
    picked = Counter(ep["picked"][fp].tolist())
    out["top_picked"] = [{"object": names.get(b, str(b)), "count": c} for b, c in picked.most_common(5)]
    return out


def per_object(ep: dict, names: dict[int, str]) -> list[dict]:
    """Target-present success per target object, best first."""
    rows = [{"object": names.get(int(t), str(t)), **rate(int((ep["outcome"][ep["target"] == t] == 0).sum()),
                                                        int((ep["target"] == t).sum()))}
            for t in np.unique(ep["target"])]
    return sorted(rows, key=lambda r: -r["rate"])


def condition_tables(ep: dict, ev: dict, present: bool, names: dict[int, str]) -> dict:
    """All tables of one condition (target present or absent, one action mode)."""
    out = {"episodes": len(ep["outcome"]), "outcomes": outcomes(ep, present), "search": search(ep, present),
           "decisions": decisions(ev), "conf_at_end": {
               o: float(np.median(ep["conf_end"][ep["outcome"] == i])) if (ep["outcome"] == i).any() else None
               for i, o in enumerate(("target_pick", "other_pick", "no_pick", "other"))}}
    if present:
        out["objects"] = per_object(ep, names)
    else:
        out["absent"] = absent_detail(ep, names)
    return out


def auroc(score: np.ndarray, label: np.ndarray) -> float | None:
    """Area under the ROC curve of `score` for the positives `label` (ties count half)."""
    pos, neg = score[label], score[~label]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


def threshold_rule(ev: dict) -> dict:
    """Confidence-threshold decisions on the resolved carries, at the lift start ("conf0") and 1 s in ("conf1")."""
    ok = ~ev["unresolved"]
    tgt, out = ev["is_target"][ok], {}
    for key in ("conf0", "conf1"):
        c = ev[key][ok]
        table = lambda th: confusion(*(int(x.sum()) for x in (  # noqa: E731
            (c >= th) & tgt, (c >= th) & ~tgt, (c < th) & tgt, (c < th) & ~tgt)))
        best = max(np.unique(np.round(c, 3)), key=lambda th: table(th)["f1"] or 0.0, default=0.5)
        out[key] = {"auroc": auroc(c, tgt), "best": {"threshold": float(best), **table(best)},
                    "fixed": {"threshold": 0.2, **table(0.2)}}
    return out


def detection(pres: dict, absn: dict) -> dict:
    """Episode-level detection table (definitions in `DEFS`), equal numbers of present and absent episodes."""
    n = min(len(pres["outcome"]), len(absn["outcome"]))
    p, a = pres["outcome"][:n], absn["outcome"][:n]
    return confusion(int((p == 0).sum()), int((a == 1).sum()), int((p != 0).sum()), int((a != 1).sum())) | {
        "fn_wrong_pick": int((p == 1).sum()), "fn_no_pick": int((p == 2).sum()), "fn_other": int((p == 3).sum()),
        "tn_no_pick": int((a == 2).sum()), "tn_other": int((a == 3).sum()), "episodes_each": n}


def split_tables(pres: tuple[dict, dict], absn: tuple[dict, dict], names: dict[int, str]) -> dict:
    """Tables pooling a split's target-present and target-absent rollouts of one action mode."""
    ev = {k: np.concatenate([pres[1][k], absn[1][k]]) for k in pres[1]} if pres[1] and absn[1] else pres[1] or absn[1]
    return {"detection": detection(pres[0], absn[0]), "decisions": decisions(ev),
            "threshold": threshold_rule(ev) if ev else None}
