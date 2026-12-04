"""Failure taxonomy of a target-finding evaluation (numpy, CPU): every episode of the per-episode records of
`tacfind/train/find_failures.py` (`failures_<split>.npz`) gets exactly one class, and each class its counts, most
affected objects and the statistics that set it apart from the successful episodes. The page block is built from this
by `failure_block.py`.

Classes. Target on the table: ok = target picked; A = no pick, the target never touched; B = no pick, the target
touched but never lifted; C = no pick, the target lifted at least once and not kept; D = another object picked (wrong
pick); E = other ends (wedge, physics, force). Target absent: ok = no pick (correct rejection); F = an object picked
(false pick); E = other ends.
"""

import json
from pathlib import Path

import numpy as np

CLASSES = {"A": "Never reached the target", "B": "Touched the target, never lifted it",
           "C": "Lifted the target, let it go", "D": "Wrong pick", "E": "Other end (wedge)",
           "F": "False pick (target absent)"}
SET_DOWN = 0.03  # m: a target released with its lowest point this close to the table was set down, not dropped


def load(path: Path) -> dict:
    """{"names": {lib: name}, cond: {"ep": {...}, "carry": {...}}} of one failures_<split>.npz."""
    z = np.load(path)
    out = {"names": {int(k): v for k, v in json.loads(str(z["names"])).items()}}
    for key in z.files:
        if key != "names":
            cond, kind, col = key.split("/")
            out.setdefault(cond, {"ep": {}, "carry": {}})[kind][col] = z[key]
    return out


def derived(ep: dict) -> dict:
    """Per-episode quantities of the target (the absent target: slot -1, NaN): slot, size, layout, touches."""
    n = len(ep["outcome"])
    rows, valid = np.arange(n), ep["scene"] >= 0
    has = (ep["scene"] == ep["target"][:, None]) & valid
    ts = np.where(has.any(1), has.argmax(1), -1)
    tsc = ts.clip(min=0)
    nan = lambda v: np.where(ts >= 0, v, np.nan)  # noqa: E731
    xy, r = ep["pos0"][..., :2], ep["radius"]
    gap = np.linalg.norm(xy - xy[rows, tsc][:, None], axis=-1) - r - r[rows, tsc][:, None]
    gap = np.where(valid & (np.arange(valid.shape[1]) != tsc[:, None]), gap, np.inf).min(1)
    centre = np.nanmean(np.where(valid[..., None], xy, np.nan).reshape(-1, 2), 0)
    return {"slot": ts, "n_obj": valid.sum(1), "radius": nan(r[rows, tsc]),
            "start_dist": nan(np.linalg.norm(xy[rows, tsc] - ep["tcp0"][:, :2], axis=-1)),
            "approach": nan(ep["dmin"][rows, tsc] - r[rows, tsc]), "gap": nan(np.where(np.isinf(gap), np.nan, gap)),
            "off_centre": nan(np.linalg.norm(xy[rows, tsc] - centre, axis=-1)),
            "t_touch": nan(np.where(ep["t_touch"][rows, tsc] >= 0, ep["t_touch"][rows, tsc], np.nan)),
            "on_s": nan(ep["on_s"][rows, tsc]), "conf_on_max": nan(np.where(
                ep["conf_on_max"][rows, tsc] >= 0, ep["conf_on_max"][rows, tsc], np.nan)),
            "n_lift": nan(ep["n_lift"][rows, tsc]), "touched_any": ep["touched"] > 0}


def classify(ep: dict, present: bool) -> np.ndarray:
    """(n,) class letter of every episode ("ok" for a success / a correct rejection); see the module docstring."""
    o = ep["outcome"]
    if not present:
        return np.select([o == 1, o == 3], ["F", "E"], "ok")
    lifted = derived(ep)["n_lift"] > 0
    return np.select([o == 0, o == 1, o == 3, ~ep["target_touched"], ~lifted], ["ok", "D", "E", "A", "B"], "C")


def carry_of(ep: dict, carry: dict) -> np.ndarray:
    """(n_carries,) row of each carry's episode in `ep` (matched by world and episode index)."""
    key = {(int(w), int(e)): i for i, (w, e) in enumerate(zip(ep["world"], ep["ep"]))}
    return np.array([key[(int(w), int(e))] for w, e in zip(carry["world"], carry["ep"])], dtype=int)


def shape_rank(ep: dict, d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rank (1 = most similar) of the picked object's shape-code cosine to the target among the scene's other objects,
    and the number of candidates (the target itself left out when it is on the table)."""
    s = ep["shape"].copy()
    rows = np.arange(len(s))
    s[rows[d["slot"] >= 0], d["slot"][d["slot"] >= 0]] = np.nan
    slot = ep["picked_slot"].clip(min=0)
    mine = s[rows, slot]
    return 1 + (np.nan_to_num(s, nan=-np.inf) > mine[:, None]).sum(1), (~np.isnan(s)).sum(1)


def median(x) -> float | None:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.median(x)) if len(x) else None


def hist(groups: dict[str, np.ndarray], edges: list[float]) -> dict:
    """Shares per bin (values outside the edges go to the end bins) of each group, with its n and median."""
    out = {"edges": edges, "groups": []}
    for name, x in groups.items():
        x = np.asarray(x, float)
        x = x[~np.isnan(x)]
        c = np.histogram(np.clip(x, edges[0], edges[-1]), edges)[0]
        out["groups"].append({"name": name, "n": int(len(x)), "median": median(x),
                              "share": (c / max(len(x), 1)).round(4).tolist()})
    return out


def objects(ep: dict, cls: np.ndarray, letter: str, names: dict, top: int = 5, min_n: int = 20) -> list[dict]:
    """The `top` target objects with the highest rate of class `letter` (at least `min_n` episodes)."""
    rows = []
    for t in np.unique(ep["target"]):
        m = ep["target"] == t
        if m.sum() >= min_n:
            rows.append({"object": names.get(int(t), str(t)), "k": int((cls[m] == letter).sum()), "n": int(m.sum())})
    return sorted(rows, key=lambda r: (-r["k"] / r["n"], r["object"]))[:top]


def typical(ep: dict, mask: np.ndarray, key: np.ndarray, n: int = 1, max_ep: int = 4) -> list[int]:
    """Rows of the `n` episodes in `mask` closest to the class median of (`key`, objects touched, episode length),
    each deviation in units of its interquartile range over the class; candidates are the first `max_ep` episodes of
    each world (a replay for the clip then needs only those)."""
    rows = np.flatnonzero(mask)
    if not len(rows):
        return []
    cols = [np.asarray(c, float)[rows] for c in (key, ep["touched"], ep["t_end"])]
    score = np.zeros(len(rows))
    for c in cols:
        c = np.nan_to_num(c, nan=np.nanmedian(c) if np.isfinite(c).any() else 0.0)
        iqr = np.subtract(*np.percentile(c, [75, 25])) or 1.0
        score += np.abs(c - np.median(c)) / iqr
    order = [int(rows[i]) for i in np.argsort(score, kind="stable") if ep["ep"][rows[i]] < max_ep]
    return order[:n]
