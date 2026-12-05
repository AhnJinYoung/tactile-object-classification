"""Operating point of the pick decision (numpy, CPU; `confuse_report.py`): the confidence distributions of the find
policy's holds by what was held and what happened, its calibration, and an offline sweep of a pick gate "a hold
counts as a pick only if statistic s >= tau" on the evaluation records (`find_failures.py`, `pick_gate.py` tau 0).

Episode-level metrics use the published definitions (`find_metrics.DEFS["detection"]`): present and absent scenes
pooled; TP = target picked, FP = an object picked in an absent scene; success = TP / present episodes. A gated-out
pick is counted two ways: pessimistic, the episode ends without a pick; optimistic, the episode continues with the
final-outcome distribution of the episodes of the same condition that contain a voluntary release of the same kind
(target / distractor) in the ungated records (an expectation; a later pick is not gated again).
"""

import numpy as np

from tacfind.diagnostics.confuse_pairs import ranks

TAUS = np.round(np.linspace(0, 1, 101), 2)
STATS = {"conf_end": "at the pick", "conf_mean": "mean over the hold", "conf_max": "max over the hold",
         "conf_last1": "mean over the last 1 s"}
GROUPS = ("target kept", "target released", "wrong pick", "false pick", "distractor released")


def auroc(score: np.ndarray, pos: np.ndarray) -> float:
    """AUROC of score for the positives pos (ties: mean rank); NaN without positives or negatives."""
    score, pos = np.asarray(score, float), np.asarray(pos, bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if not n1 or not n0:
        return float("nan")
    return float((ranks(score)[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


def carry_groups(rec: dict) -> dict[str, dict[str, np.ndarray]]:
    """Resolved carries of both conditions by group (`GROUPS`), each a dict of the carry columns."""
    out = {g: [] for g in GROUPS}
    for cond in ("present", "absent"):
        c = rec[cond]["carry"]
        ok = ~c["unresolved"]
        tag = np.where(c["is_target"], np.where(c["accepted"], 0, 1),
                       np.where(c["accepted"], 2 if cond == "present" else 3, 4))
        for i, g in enumerate(GROUPS):
            m = ok & (tag == i)
            out[g].append({k: v[m] for k, v in c.items()})
    return {g: {k: np.concatenate([r[k] for r in rows]) for k in rows[0]} for g, rows in out.items()}


def distributions(groups: dict, stats: list[str], levels=(0.1, 0.2, 0.3, 0.4, 0.5)) -> dict:
    """Per statistic and group: n, quartiles, share above each level; AUROC target kept vs wrong / false picks."""
    out = {}
    for s in stats:
        row = {g: {"n": int(len(v[s])), "q": np.percentile(v[s], [25, 50, 75]).tolist() if len(v[s]) else None,
                   "above": {f"{t:g}": float((v[s] >= t).mean()) if len(v[s]) else None for t in levels}}
               for g, v in groups.items() if s in v}
        kept = np.concatenate([groups["target kept"][s], groups["wrong pick"][s], groups["false pick"][s]])
        pos = np.arange(len(kept)) < len(groups["target kept"][s])
        out[s] = row | {"auroc_kept": auroc(kept, pos)}
    return out


def reliability(groups: dict, stat: str, bins: int = 10) -> dict:
    """P(the held object is the target | statistic bin) over all resolved carries, with counts."""
    x = np.concatenate([v[stat] for v in groups.values()])
    y = np.concatenate([np.full(len(v[stat]), g.startswith("target")) for g, v in groups.items()])
    b = np.minimum((x * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    return {"edges": np.linspace(0, 1, bins + 1).tolist(), "n": n.tolist(),
            "p_target": (np.bincount(b, y, minlength=bins) / np.maximum(n, 1)).tolist(),
            "mean_conf": (np.bincount(b, x, minlength=bins) / np.maximum(n, 1)).tolist()}


def pick_stat(rec: dict, cond: str, stat: str) -> np.ndarray:
    """(episodes,) the statistic of each episode's pick (the accepted carry), NaN without a pick."""
    ep, c = rec[cond]["ep"], rec[cond]["carry"]
    if stat == "conf_end":  # the episode's last confidence is the one at the pick
        return np.where(ep["outcome"] <= 1, ep["conf_end"], np.nan)
    key = {(int(w), int(e)): i for i, (w, e) in enumerate(zip(ep["world"], ep["ep"]))}
    out = np.full(len(ep["outcome"]), np.nan)
    for w, e, v in zip(c["world"][c["accepted"]], c["ep"][c["accepted"]], c[stat][c["accepted"]]):
        out[key[(int(w), int(e))]] = v
    return out


def after_release(rec: dict) -> dict[str, np.ndarray]:
    """Final-outcome distributions (success, wrong / false pick, no pick) of the episodes with a voluntary release:
    "present_target", "present_distractor", "absent_distractor" (the optimistic counterfactual)."""
    out = {}
    for cond, kind in (("present", True), ("present", False), ("absent", False)):
        ep, c = rec[cond]["ep"], rec[cond]["carry"]
        rel = ~c["accepted"] & ~c["unresolved"] & (c["is_target"] == kind)
        has = np.isin(ep["world"] * 10 ** 6 + ep["ep"], c["world"][rel] * 10 ** 6 + c["ep"][rel])
        o = ep["outcome"][has]
        out[f"{cond}_{'target' if kind else 'distractor'}"] = np.array(
            [(o == 0).mean(), (o == 1).mean(), (o >= 2).mean()]) if has.any() else np.array([0.0, 0.0, 1.0])
    return out


def sweep(rec: dict, stat: str, w_p: np.ndarray | None = None, w_a: np.ndarray | None = None,
          s_p: np.ndarray | None = None, s_a: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Episode-level metrics (len(TAUS),) of the gate on `stat` (or given pick statistics s_p, s_a), pessimistic and
    optimistic; w_p, w_a: episode weights (bootstrap counts), default 1."""
    o_p, o_a = rec["present"]["ep"]["outcome"], rec["absent"]["ep"]["outcome"]
    s_p = pick_stat(rec, "present", stat) if s_p is None else s_p
    s_a = pick_stat(rec, "absent", stat) if s_a is None else s_a
    w_p = np.ones(len(o_p)) if w_p is None else w_p
    w_a = np.ones(len(o_a)) if w_a is None else w_a
    keep_p = np.nan_to_num(s_p, nan=-1)[:, None] >= TAUS  # (E, T) the pick survives the gate
    keep_a = np.nan_to_num(s_a, nan=-1)[:, None] >= TAUS
    tp0, wr0, fp0 = (w_p * (o_p == 0)) @ keep_p, (w_p * (o_p == 1)) @ keep_p, (w_a * (o_a == 1)) @ keep_a
    gt, gw, gf = (w_p * (o_p == 0)) @ ~keep_p, (w_p * (o_p == 1)) @ ~keep_p, (w_a * (o_a == 1)) @ ~keep_a
    d = after_release(rec)
    out = {}
    for mode, (tp, wr, fp) in {"pessimistic": (tp0, wr0, fp0), "optimistic": (
            tp0 + gt * d["present_target"][0] + gw * d["present_distractor"][0],
            wr0 + gt * d["present_target"][1] + gw * d["present_distractor"][1],
            fp0 + gf * d["absent_distractor"][1])}.items():
        n_p, n_a = w_p.sum(), w_a.sum()
        prec, rec_ = tp / np.maximum(tp + fp, 1e-9), tp / n_p
        out[mode] = {"success": tp / n_p, "wrong_pick": wr / n_p, "false_pick": fp / n_a, "precision": prec,
                     "recall": rec_, "f1": 2 * prec * rec_ / np.maximum(prec + rec_, 1e-9),
                     "accuracy": (tp + n_a - fp) / (n_p + n_a), "pick_precision": tp / np.maximum(tp + wr, 1e-9)}
    return out


def operating_points(curve: dict) -> dict:
    """The taus of the highest F1, accuracy and success, and the sweet spot: the highest F1 with the success within
    0.01 of its maximum; each with every metric of the curve there."""
    f1, acc, succ = curve["f1"], curve["accuracy"], curve["success"]
    sweet = np.where(succ >= succ.max() - 0.01, f1, -1).argmax()
    pick = {"max_f1": int(f1.argmax()), "max_accuracy": int(acc.argmax()), "max_success": int(succ.argmax()),
            "sweet": int(sweet)}
    return {k: {"tau": float(TAUS[i]), **{m: float(v[i]) for m, v in curve.items()}} for k, i in pick.items()}


def bootstrap(rec: dict, stat: str, mode: str, n: int = 200, seed: int = 0) -> dict:
    """95 % intervals of the tau and the metrics at the max-F1 and sweet-spot operating points (episodes
    resampled within each condition)."""
    rng = np.random.default_rng(seed)
    n_p, n_a = len(rec["present"]["ep"]["outcome"]), len(rec["absent"]["ep"]["outcome"])
    s_p, s_a = pick_stat(rec, "present", stat), pick_stat(rec, "absent", stat)
    rows = {"max_f1": [], "sweet": []}
    for _ in range(n):
        c = sweep(rec, stat, rng.multinomial(n_p, np.ones(n_p) / n_p).astype(float),
                  rng.multinomial(n_a, np.ones(n_a) / n_a).astype(float), s_p, s_a)[mode]
        op = operating_points(c)
        for k in rows:
            rows[k].append([op[k]["tau"], op[k]["f1"], op[k]["success"], op[k]["accuracy"]])
    return {k: dict(zip(("tau", "f1", "success", "accuracy"), np.percentile(np.array(v), [2.5, 97.5], 0).T.tolist()))
            for k, v in rows.items()}


def platt(x: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[float, float]:
    """Platt scaling p = sigmoid(a logit(x) + b) fitted by Newton's method on confidences x, labels y."""
    t = np.log(np.clip(x, 1e-6, 1 - 1e-6) / np.clip(1 - x, 1e-6, 1))
    w = np.zeros(2)
    X = np.stack([t, np.ones_like(t)], 1)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        h = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        w -= np.linalg.solve(h, X.T @ (p - y))
    return float(w[0]), float(w[1])


def calibrated(x: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    """Platt-mapped confidences."""
    t = np.log(np.clip(x, 1e-6, 1 - 1e-6) / np.clip(1 - x, 1e-6, 1))
    return 1 / (1 + np.exp(-(ab[0] * t + ab[1])))


def relative_stat(rec: dict, cond: str) -> np.ndarray:
    """(episodes,) confidence at the pick minus the highest confidence felt on any other object of the episode
    (0 when nothing else was touched); NaN without a pick. Shifted by +0.5 into the gate's tau range."""
    ep = rec[cond]["ep"]
    other = np.where(ep["conf_on_max"] >= 0, ep["conf_on_max"], 0.0)
    rows = np.arange(len(other))
    slot = ep["picked_slot"].clip(min=0)
    other[rows, slot] = 0.0
    rel = ep["conf_end"] - other.max(1)
    return np.where(ep["picked_slot"] >= 0, rel + 0.5, np.nan)


def ece(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of confidences x (n,) for binary labels y (n,)."""
    b = np.minimum((x * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    gap = np.abs(np.bincount(b, x, minlength=bins) - np.bincount(b, y, minlength=bins))
    return float(gap.sum() / max(n.sum(), 1))


def transfer(rec_tr: dict, rec_te: dict, stat: str = "conf_end") -> dict:
    """Does a gate tuned on the training objects carry over to the zero-shot objects? Platt scaling of the max
    confidence over a carry fitted on the training carries and the zero-shot calibration error before / after it; the
    training sweet-spot tau applied to the zero-shot curve vs the zero-shot optimum (offline, both modes)."""
    def xy(rec: dict) -> tuple[np.ndarray, np.ndarray]:
        g = carry_groups(rec)
        return (np.concatenate([v["conf_max"] for v in g.values()]),
                np.concatenate([np.full(len(v["conf_max"]), k.startswith("target")) for k, v in g.items()]))
    (x_tr, y_tr), (x_te, y_te) = xy(rec_tr), xy(rec_te)
    ab = platt(x_tr, y_tr.astype(float))
    out = {"platt_ab": ab, "ece_zero_shot_raw": ece(x_te, y_te), "ece_zero_shot_platt": ece(calibrated(x_te, ab), y_te),
           "ece_train_raw": ece(x_tr, y_tr), "ece_train_platt": ece(calibrated(x_tr, ab), y_tr)}
    c_tr, c_te = sweep(rec_tr, stat), sweep(rec_te, stat)
    for m in c_tr:
        i = operating_points(c_tr[m])["sweet"]["tau"]
        k = int(round(i * 100))
        out[m] = {"train_tau": i, "at_train_tau": {kk: float(v[k]) for kk, v in c_te[m].items()},
                  "zero_shot_sweet": operating_points(c_te[m])["sweet"]}
    return out
