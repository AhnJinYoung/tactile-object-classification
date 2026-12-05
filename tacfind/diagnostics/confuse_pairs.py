"""Pair tables of the confusability analysis (numpy, CPU; `confuse_report.py`): for every ordered pair (target Y,
other object X) of one split, how different the two are as shapes, as shape codes and as touches, and how often the
find policy picked X when Y was the target (present: wrong pick; absent: false pick).

Inputs are the files of `confusability.py` (library.npz/json, touch_<split>.npz) and the failure records
(`find_failures.py`, failures_<split>.npz). Distances are in mm; touch confusions are per 1.5 s window.
"""

import json
from pathlib import Path

import numpy as np

from tacfind.report.failures import load

TOUCH_HEADS = ("z_touch_linear", "z_touch_knn", "e_touch_linear", "e_touch_knn", "code", "conf")


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks (mean rank of ties) of a 1-D array."""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, r) / cnt)[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of the finite pairs of a and b."""
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(ranks(a[m]), ranks(b[m]))[0, 1]) if m.sum() > 2 else float("nan")


def token_distance(tokens: np.ndarray) -> np.ndarray:
    """(L, L) symmetric mean over both objects' tokens of the cosine distance to the nearest token of the other.

    Args:
        tokens: (L, M, D) target tokens.
    """
    t = tokens.astype(np.float32)
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    d = 1 - np.einsum("imd,jnd->ijmn", t, t)  # (L, L, M, M)
    return 0.5 * (d.min(3).mean(2) + d.min(2).mean(2))


def library_pairs(lib: dict) -> dict[str, np.ndarray]:
    """(L, L) pair matrices of the whole library: geometry (mm; shape: % of the RMS radius), sizes, shape codes."""
    z = lib["z"] / np.linalg.norm(lib["z"], axis=1, keepdims=True)
    ext = lib["felt_extents"] * 1000
    out = {f"{c}_{k}": lib[f"{c}_chamfer_{k}"] * (100 if k == "shape" else 1000)
           for c in ("vis", "felt") for k in ("raw", "aligned", "shape")}
    out |= {"d_extent_max": np.abs(ext[:, None] - ext[None]).max(-1),  # mm, largest of the 3 sorted-extent gaps
            "d_extent_min": np.abs(ext[:, None, 2] - ext[None, :, 2]),  # mm, smallest extents (pinch aperture)
            "d_extent_mid": np.abs(ext[:, None, 1] - ext[None, :, 1]),  # mm, middle extents (enclosing aperture)
            "d_radius": np.abs(lib["felt_radius"][:, None] - lib["felt_radius"][None]) * 1000,
            "vol_ratio": np.maximum(lib["volume"][:, None], lib["volume"][None]) / np.minimum(
                lib["volume"][:, None], lib["volume"][None]),
            "latent_cos": z @ z.T, "token_dist": token_distance(lib["tokens"])}
    return out


def touch_pairs(touch: dict) -> dict[str, np.ndarray]:
    """(n, n) symmetric pairwise confusion 1 - (P + P.T) / 2 of every touch head, and the confidence tables
    as given (conf_mean_*[X, Y]: touching X, target Y; conf_pair_auroc_*[Y, X])."""
    out = {f"confuse_{h}": 1 - (touch[f"pair_{h}"] + touch[f"pair_{h}"].T) / 2 for h in TOUCH_HEADS}
    for v in out.values():
        np.fill_diagonal(v, np.nan)
    return out | {k: touch[k] for k in touch if k.startswith("conf_")}


def error_counts(ep: dict, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """picks[Y, X] = episodes with target Y in which X was picked (X not the target), exposed[Y, X] = episodes with
    target Y and X on the table; split positions (ids = library indices of the split)."""
    pos = np.full(ids.max() + 1, -1)
    pos[ids] = np.arange(len(ids))
    n = len(ids)
    y, scene = pos[ep["target"]], np.where(ep["scene"] >= 0, pos[ep["scene"].clip(0)], -1)
    exposed, picks = np.zeros((n, n)), np.zeros((n, n))
    for k in range(scene.shape[1]):
        m = (scene[:, k] >= 0) & (scene[:, k] != y)
        np.add.at(exposed, (y[m], scene[m, k]), 1)
    wrong = (ep["outcome"] == 1) & (ep["picked"] >= 0)
    np.add.at(picks, (y[wrong], pos[ep["picked"][wrong]]), 1)
    np.fill_diagonal(picks, 0)
    return picks, exposed


def split_data(conf_dir: Path, fail_dir: Path, split: str) -> dict:
    """Everything per split: names, library ids, library pairs restricted to the split, touch pairs, error counts
    (present / absent) and the failure records."""
    lib = dict(np.load(conf_dir / "library.npz"))
    meta = json.loads((conf_dir / "library.json").read_text())
    ids = np.array([i for i, s in enumerate(meta["split"]) if s == split])
    sub = {k: v[np.ix_(ids, ids)] for k, v in library_pairs(lib).items()}
    touch = touch_pairs(dict(np.load(conf_dir / f"touch_{split}.npz")))
    rec = load(fail_dir / f"failures_{split}.npz")
    out = {"names": [meta["names"][i] for i in ids], "ids": ids, "lib": lib, "meta": meta, "rec": rec,
           **sub, **touch}
    for cond in ("present", "absent"):
        out[f"picks_{cond}"], out[f"exposed_{cond}"] = error_counts(rec[cond]["ep"], ids)
    return out


def linkage_order(d: np.ndarray) -> np.ndarray:
    """Leaf order of an average-linkage clustering of the symmetric distance matrix d (n, n)."""
    clusters = {i: [i] for i in range(len(d))}
    while len(clusters) > 1:
        keys = list(clusters)
        best = min(((a, b) for i, a in enumerate(keys) for b in keys[i + 1:]),
                   key=lambda p: d[np.ix_(clusters[p[0]], clusters[p[1]])].mean())
        clusters[best[0]] = clusters[best[0]] + clusters.pop(best[1])
    return np.array(next(iter(clusters.values())))


def groups(d: np.ndarray, thr: float) -> list[list[int]]:
    """Complete-linkage groups: every two members closer than thr (greedy merging of the closest groups)."""
    g = [[i] for i in range(len(d))]
    while True:
        best, pair = thr, None
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                far = d[np.ix_(g[i], g[j])].max()
                if far < best:
                    best, pair = far, (i, j)
        if pair is None:
            return sorted((sorted(x) for x in g if len(x) > 1), key=len, reverse=True)
        g[pair[0]] += g.pop(pair[1])
