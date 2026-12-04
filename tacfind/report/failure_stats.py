"""Per-class statistics of the failure taxonomy (`failures.py`) for the report's failure-cases block
(`failure_block.py`): classes and derived quantities per split, the furthest stage the target reached, and per class
its counts, most affected objects, key numbers and the histogram that sets it apart from the successes (numpy, CPU).
"""

from collections import Counter

import numpy as np

from tacfind.report.failures import CLASSES, SET_DOWN, carry_of, classify, derived, hist, median, objects, shape_rank, \
    typical


def analyse(rec: dict) -> dict:
    """Per split: classes, derived quantities and carries of both conditions, and the object names."""
    out = {"names": rec["names"]}
    for cond in ("present", "absent"):
        ep, cv = rec[cond]["ep"], rec[cond]["carry"]
        out[cond] = {"ep": ep, "cv": cv, "d": derived(ep), "cls": classify(ep, cond == "present"),
                     "row": carry_of(ep, cv) if len(cv.get("world", [])) else np.zeros(0, int)}
    return out


def stage_of(a: dict) -> np.ndarray:
    """Furthest stage the target reached in each present episode: 0 not touched, 1 touched, 2 lifted, 3 kept."""
    ep, d = a["ep"], a["d"]
    return np.select([a["cls"] == "ok", d["n_lift"] > 0, ep["target_touched"]], [3, 2, 1], 0)


def target_carries(a: dict) -> dict:
    """Target carries of the present episodes: released (rejected), kept (accepted) and cut off (unresolved)."""
    cv = a["cv"]
    t = cv["is_target"]
    return {"released": t & ~cv["accepted"] & ~cv["unresolved"], "kept": t & cv["accepted"],
            "cut": t & cv["unresolved"]}


def cards(an: dict) -> dict:
    """Per class: {split: {"k", "n", "fail", "numbers": {...}, "chart": hist, "objects": [...], "facts": {...}}}."""
    out = {c: {} for c in CLASSES}
    for split, a in an.items():
        p, ab = a["present"], a["absent"]
        ep, d, cls, n = p["ep"], p["d"], p["cls"], len(p["cls"])
        ok = cls == "ok"
        tc, cv, row = target_carries(p), p["cv"], p["row"]
        names = a["names"]
        rank, cand = shape_rank(ep, d)
        for c in "ABCDE":
            m = cls == c
            out[c][split] = {"k": int(m.sum()), "n": n, "fail": int((cls != "ok").sum()),
                             "objects": objects(ep, cls, c, names)}
        A, B, C, D = (cls == c for c in "ABCD")
        out["A"][split] |= {"nothing": int((ep["touched"][A] == 0).sum()), "radius": median(d["radius"][A]),
                            "radius_ok": median(d["radius"][ok]), "approach": median(d["approach"][A]),
                            "searching": int((ep["bins"][A, 3] > 0).sum()), "off": median(d["off_centre"][A]),
                            "off_ok": median(d["off_centre"][ok]),
                            "chart": hist({"never reached (A)": 100 * d["radius"][A], "success": 100 * d["radius"][ok]},
                                          [2, 3, 4, 5, 6, 8, 10, 12, 15, 20])}
        out["B"][split] |= {"conf": median(d["conf_on_max"][B]), "conf_ok": median(d["conf_on_max"][ok]),
                            "on_s": median(d["on_s"][B]), "on_ok": median(d["on_s"][ok]),
                            "chart": hist({"touched, not lifted (B)": d["conf_on_max"][B],
                                           "success": d["conf_on_max"][ok]}, list(np.linspace(0, 1, 11)))}
        rel_c = tc["released"] & np.isin(row, np.flatnonzero(C))
        cut_c = {int(r) for r in row[tc["cut"]]} & set(np.flatnonzero(C).tolist())
        out["C"][split] |= {"conf": median(cv["conf_max"][rel_c]), "conf_ok": median(cv["conf_max"][tc["kept"]]),
                            "set_down": int((cv["h_release"][rel_c] < SET_DOWN).sum()), "released": int(rel_c.sum()),
                            "carry_s": median(cv["carry_s"][rel_c]), "cut": len(cut_c),
                            "chart": hist({"released target carries (C)": cv["conf_max"][rel_c],
                                           "kept (success)": cv["conf_max"][tc["kept"]]}, list(np.linspace(0, 1, 11)))}
        st = stage_of(p)
        out["D"][split] |= {"stage": np.bincount(st[D], minlength=3)[:3].tolist(), "rank1": int((rank[D] == 1).sum()),
                            "chance": float(np.mean(1 / np.maximum(cand[D], 1))) if D.any() else None,
                            "conf": median(ep["conf_end"][D]), "conf_ok": median(ep["conf_end"][ok]),
                            "pairs": pairs(ep, D, names),
                            "chart": hist({"wrong pick (D)": ep["conf_end"][D], "success": ep["conf_end"][ok]},
                                          list(np.linspace(0, 1, 11)))}
        out["E"][split] |= {"chart": None}
        F, aep = ab["cls"] == "F", ab["ep"]
        r2, c2 = shape_rank(aep, ab["d"])
        out["F"][split] = {"k": int(F.sum()), "n": len(F), "fail": int((ab["cls"] != "ok").sum()),
                           "objects": objects(aep, ab["cls"], "F", names), "rank1": int((r2[F] == 1).sum()),
                           "chance": float(np.mean(1 / np.maximum(c2[F], 1))) if F.any() else None,
                           "conf": median(aep["conf_end"][F]), "pairs": pairs(aep, F, names),
                           "chart": hist({"false pick (F)": aep["conf_end"][F], "correct pick (target present)":
                                          ep["conf_end"][ok]}, list(np.linspace(0, 1, 11)))}
    return out


def pairs(ep: dict, m: np.ndarray, names: dict, top: int = 3) -> list[str]:
    """The most common (target -> picked object) pairs of the episodes `m`, with counts."""
    got = Counter(zip(ep["target"][m].tolist(), ep["picked"][m].tolist())).most_common(top)
    return [f"{names.get(t, t)} -> {names.get(p, p)} ({c})".replace("_", " ") for (t, p), c in got]


def clip_select(a: dict, split: str, episodes: int) -> dict:
    """The typical episode of every class of one split (`failures.typical`) for `failure_clips.py`, keyed by the
    statistic its card shows."""
    out = []
    for cond, letters in (("present", "ABCDE"), ("absent", "F")):
        p = a[cond]
        ep, d, cls = p["ep"], p["d"], p["cls"]
        conf_carry = np.full(len(cls), np.nan)  # highest confidence of the episode's last released target carry
        rel = target_carries(p)["released"] if cond == "present" else np.zeros(0, bool)
        conf_carry[p["row"][rel]] = p["cv"]["conf_max"][rel]
        key = {"A": d["radius"], "B": d["conf_on_max"], "C": conf_carry, "D": ep["conf_end"], "E": ep["t_end"],
               "F": ep["conf_end"]}
        cut = np.zeros(len(cls), bool)  # still carrying the target at the time limit: C's typical one is a release
        if cond == "present":
            cut[p["row"][target_carries(p)["cut"]]] = True
        for c in letters:
            for r in typical(ep, (cls == c) & ~(cut & (c == "C")), key[c]):
                out.append({"class": c, "condition": cond, "world": int(ep["world"][r]), "episode": int(ep["ep"][r]),
                            "outcome": int(ep["outcome"][r]), "target": int(ep["target"][r]),
                            "t_end": float(ep["t_end"][r]), "file": f"clips/{split}_{c}.mp4",
                            "why": f"typical of class {c}: closest to the class median of the card's statistic, "
                                   "objects touched and episode length"})
    return {"split": split, "episodes": episodes, "clips": out}
