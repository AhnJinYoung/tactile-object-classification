"""GSO shape groups for the report's Objects tab: objects of almost the same shape and size, from the pairwise
distances of `gso_shapes.py` (brought back as `runs/dev/gso/shapes.npz`). `gso_section.py` adds the result to the
page data; `docs/report/src/gso_groups.js` draws it.

Complete linkage: a group only forms while every two of its members are closer than the level, so a chain of
small steps (A like B, B like C) can never put two clearly different objects together, which average or single
linkage allow. Two objects count as alike at a level X when their aligned surfaces differ by less than X mm on
average AND no side of their principal boxes differs by more than `GAP_RATIO` x X mm: the average surface gap alone
under-reports size (a pill bottle 25 mm shorter than a toy figure was 2.4 mm from it). The groups are stored at
several levels (`LEVELS`, mm); the page lets the reader choose.
"""

from pathlib import Path

import numpy as np

LEVELS = (2.0, 3.0, 4.0, 6.0, 8.0)  # mm: largest aligned Chamfer distance between two members of one group
DEFAULT = 4.0                      # the level shown first (the YCB study's "inherently ambiguous" distance)
GAP_RATIO = 3.0                    # largest side difference allowed at a level, in units of the level


def pair_matrix(n: int, i: np.ndarray, j: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(n, n) symmetric matrix of pair values v (P,) at (i, j); inf where no pair was measured, 0 on the diagonal."""
    d = np.full((n, n), np.inf)
    d[i, j] = d[j, i] = v
    np.fill_diagonal(d, 0)
    return d


def complete_linkage(d: np.ndarray, stop: float) -> list[tuple[int, int, float]]:
    """Merges (a, b, height) of complete-linkage clustering of the distance matrix d (n, n), up to height `stop`.
    Cluster ids are the index of their first member; heights never decrease, so a cut at a level is a prefix."""
    d = d.astype(float).copy()
    np.fill_diagonal(d, np.inf)
    merges = []
    while True:
        a, b = np.unravel_index(np.argmin(d), d.shape)
        if d[a, b] >= stop:
            return merges
        a, b = min(a, b), max(a, b)
        merges.append((int(a), int(b), float(d[a, b])))
        d[a] = d[:, a] = np.maximum(d[a], d[b])  # complete linkage: the farthest pair of the two
        d[a, a] = np.inf
        d[b] = d[:, b] = np.inf


def cut(merges: list[tuple[int, int, float]], n: int, level: float) -> list[list[int]]:
    """Groups (lists of indices) of the merges below `level`; every index in exactly one group."""
    owner = np.arange(n)
    for a, b, h in merges:
        if h >= level:
            break
        owner[owner == b] = a
    return [np.flatnonzero(owner == k).tolist() for k in np.unique(owner)]


def describe(members: list[int], d: np.ndarray, gap: np.ndarray, ext: np.ndarray) -> dict:
    """{rep (the medoid: smallest summed distance to the others), spread_mm (largest distance between two members),
    gap_mm (largest size gap), size_mm: [[min, max] per principal axis, longest first]}."""
    sub = d[np.ix_(members, members)]
    return {"rep": members[int(sub.sum(1).argmin())], "spread_mm": round(float(sub.max()), 2),
            "gap_mm": round(float(gap[np.ix_(members, members)].max()), 1),
            "size_mm": [[round(float(lo), 1), round(float(hi), 1)]
                        for lo, hi in zip(ext[members].min(0), ext[members].max(0))]}


def shape_groups(shapes: Path, names: list[str]) -> dict | None:
    """Page data of the GSO shape groups; None when `shapes` (gso_shapes output) is missing.

    Args:
        shapes: npz of `gso_shapes.shape_distances`. names: object names in page order (the GSO table's).
    Returns:
        {levels, default, gap_ratio, max_gap_mm, pairs, floor_mm (median sampling floor), extents_mm ([3] per page object or
        null), groups: {level: [{members (page indices), rep, spread_mm, gap_mm, size_mm}], biggest first}}.
    """
    if not shapes.is_file():
        return None
    s = np.load(shapes)
    n, page = len(s["names"]), {k: p for p, k in enumerate(names)}
    d, gap = pair_matrix(n, s["i"], s["j"], s["chamfer_mm"]), pair_matrix(n, s["i"], s["j"], s["gap_mm"])
    merges = complete_linkage(np.maximum(d, gap / GAP_RATIO), max(LEVELS))
    to_page = [page[k] for k in s["names"]]
    groups = {}
    for level in LEVELS:
        found = []
        for g in cut(merges, n, level):
            desc = describe(g, d, gap, s["extents_mm"])
            found.append(desc | {"members": sorted(g, key=lambda k: d[desc["rep"], k])})  # from the rep outwards
        found.sort(key=lambda g: (-len(g["members"]), names[to_page[g["rep"]]]))
        groups[f"{level:g}"] = [g | {"rep": to_page[g["rep"]], "members": [to_page[k] for k in g["members"]]}
                                for g in found]
    extents = [None] * len(names)
    for k, e in zip(to_page, s["extents_mm"]):
        extents[k] = [round(float(x), 1) for x in e]
    return {"levels": list(LEVELS), "default": DEFAULT, "gap_ratio": GAP_RATIO, "max_gap_mm": float(s["max_gap_mm"]), "pairs": len(s["i"]),
            "floor_mm": round(float(np.median(s["floor_mm"])), 2), "extents_mm": extents, "groups": groups}
