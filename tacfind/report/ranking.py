"""Reward-independent comparison of run versions for the Reports tab: the behaviour measures every version logs on a
common scale, and the ranking that picks the versions drawn in the all-versions figures (`version_figs`).

Score of a version, compared in this order (higher is better): training objects lifted at least once; best share of
steps holding an object off the table (carried share when logged, else grab_frac); best share of steps with a pad
on an object. "Best" is the highest trailing mean over 10 logs. Invalid versions rank after all valid ones, so they
are drawn only when fewer than `TOP_N` valid versions exist.
"""

import numpy as np

from tacfind.report.progress import series, smooth

TOP_N = 5  # versions drawn in the all-versions figures
CARRIED = "rollout/held_carried_frac"  # carried share (`collect.grab_mode` carried), logged by runs from v5 on


def hold_key(rows: list[dict]) -> str:
    """Metric of the share of steps holding an object off the table: the carried share when logged, else grab."""
    return CARRIED if len(series(rows, CARRIED)[1]) else "rollout/grab_frac"


def best(rows: list[dict], key: str, window: int = 10) -> float | None:
    """Highest trailing mean over `window` logs of `key` (None when never logged)."""
    _, v = series(rows, key)
    return float(smooth(v, window)[0].max()) if len(v) else None


def lifted_curve(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """(million steps, number of distinct objects with a lift success so far) at every log."""
    seen, x, y = set(), [], []
    for r in rows:
        seen |= {k for k, v in r.items() if k.startswith("lift_obj/") and isinstance(v, (int, float)) and v > 0}
        x.append(r["step"] / 1e6)
        y.append(len(seen))
    return np.array(x), np.array(y)


def score(rows: list[dict]) -> tuple[float, float, float]:
    """(objects lifted at least once, best hold share, best contact share); a measure never logged counts 0."""
    lifted = float(lifted_curve(rows)[1][-1]) if rows else 0.0
    return lifted, best(rows, hold_key(rows)) or 0.0, best(rows, "rollout/contact_frac") or 0.0


def rank(runs: dict[str, tuple[list[dict], bool]]) -> list[str]:
    """Versions best first, invalid ones after every valid one; `runs` = {version: (metrics rows, invalid)}."""
    return sorted(runs, key=lambda v: (runs[v][1], *(-s for s in score(runs[v][0]))))
