"""Diagnosis figures of a matcher that finds objects but does not grip them (v37, against v36b), used by
`story_search.py`: training signals with a collapse marked, what the hand does around the first touch, whether the
policy tells an object from the table, and every object at every checkpoint. Laptop side, CPU (matplotlib).
Input, all measured: metrics.jsonl (and `collapsed/metrics.jsonl`, the rows of a run that was continued from an earlier
checkpoint), `touch_response/<version>_<M>M.json` (tacfind/diagnostics/touch_response.py), `tests_<M>M/`.
"""

import json
from collections.abc import Iterable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tacfind.report.story_free import object_counts  # noqa: E402
from tacfind.report.story_run import BIG, REF, RUN, smoothed  # noqa: E402
from tacfind.report.version_figs import save  # noqa: E402

GONE, MARK = "#8c8c8c", "#262626"  # the discarded, collapsed part of a run; the line that marks the collapse
SIGNALS = (("rollout/success_pregrasp", "success starting near an object", 100, "% of episodes", 15),
           ("rollout/success_search", "success from search starts", 100, "% of episodes", 25),
           ("rollout/first_touch_within_5s_search", "search: touch within 5 s", 100, "% of episodes", 25),
           ("loss/value", "error of the value estimate (log scale)", 1, "value loss", 1),
           ("ppo/halted", "updates cut off by the safety stop", 100, "% of updates", 15),
           ("ppo/epochs", "passes over each batch of data", 1, "passes", 25))
AROUND = (("touching", "a fingertip is on the object", 100, "% of episodes"),
          ("speed_m_s", "hand speed", 100, "cm/s"), ("gap_m", "gap between thumb and fingers", 100, "cm"))


def collapse_figure(run: list[dict], gone: list[dict], ref: list[dict], names: tuple[str, str],
                    at: list[float], path: Path) -> None:
    """`SIGNALS` against million env steps: run (orange), its discarded part `gone` (grey), reference (blue); a dashed
    line at each collapse, `at` million env steps."""
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))
        for ax, (key, title, scale, unit, w) in zip(axes.flat, SIGNALS):
            for rows, name, color in ((ref, names[1], REF), (gone, f"{names[0]}, collapsed part", GONE),
                                      (run, names[0], RUN)):
                x, y = smoothed(rows, key, scale, w)
                if len(y):
                    ax.plot(x, y, color=color, lw=2.4 if w > 1 else 1.4, label=name)
            for x in at:
                ax.axvline(x, color=MARK, ls="--", lw=1.4)
            ax.set_xlim(0, max(gone[-1]["step"], run[-1]["step"]) / 1e6)
            if key == "loss/value":
                ax.set_yscale("log")
            else:
                ax.set_ylim(0, 4.2 if key == "ppo/epochs" else 100)
            ax.set_title(title, loc="left")
            ax.set_ylabel(unit)
        axes[0, 1].legend(loc="upper left", frameon=False)
        axes[0, 0].annotate("collapses", (at[0], 96), xytext=(-6, 0), textcoords="offset points", ha="right", va="top",
                            fontsize=13)
        for ax in axes[1]:
            ax.set_xlabel("million env steps")
        fig.tight_layout()
        save(fig, path)


def responses(store: Path) -> dict[tuple[str, int], dict]:
    """{(version, million env steps): measurements} of `store`/touch_response, by version and step."""
    found = [json.loads(p.read_text()) for p in (store / "touch_response").glob("*.json")]
    return {(d["version"], round(d["env_steps"] / 1e6)): d
            for d in sorted(found, key=lambda d: (d["version"], d["env_steps"]))}


def near(m: int, steps: Iterable[int]) -> int | None:
    """The step within 5 M of `m` (million env steps), None without one: runs save at 400 M or at 403 M."""
    return next((s for s in steps if abs(s - m) <= 5), None)


def touch_figure(data: dict[tuple[str, int], dict], names: tuple[str, str], path: Path) -> None:
    """`AROUND` from 1 s before to 4 s after the first touch of a search: the run's newest checkpoint and the
    reference's newest one up to there (solid), and the oldest one both have (dashed, if it is another); run orange,
    reference blue."""
    own, other = (sorted(m for v, m in data if v == n) for n in names)
    both = [m for m in own if near(m, other)]
    solid = {names[0]: own[-1], names[1]: max((m for m in other if m <= own[-1] + 2), default=other[0])}
    dashed = {names[0]: both[0], names[1]: near(both[0], other)} if both else solid
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        for ax, (key, title, scale, unit) in zip(axes, AROUND):
            for v, color in ((names[1], REF), (names[0], RUN)):
                for m, ls in {dashed[v]: "--", solid[v]: "-"}.items():
                    d = data[v, m]["first_touch"]
                    y = [np.nan if q is None else q * scale for q in d[key]]
                    ax.plot(d["seconds"], y, color=color, ls=ls, lw=2.6 if ls == "-" else 1.8, label=f"{v}, {m} M")
            ax.axvline(0, color=MARK, lw=1)
            ax.set_ylim(0, 100 if key == "touching" else None)
            ax.set_title(title, loc="left")
            ax.set_ylabel(unit)
            ax.set_xlabel("seconds from the first touch")
        axes[0].legend(loc="upper right", frameon=False)
        fig.tight_layout()
        save(fig, path)


def contact_table(data: dict[tuple[str, int], dict]) -> dict:
    """Per version and checkpoint: how often a search touches an object or only the table, the hand speed before and
    after, and how well the policy's last layer separates the two (area under the ROC curve)."""
    speed = lambda c: " to ".join("-" if c[k] is None else f"{100 * c[k]:.0f}"  # noqa: E731
                                  for k in ("speed_before", "speed_after")) + " cm/s"
    rows = []
    for (v, m), d in data.items():
        o, t = d["contacts"]["object"], d["contacts"]["table"]
        rows.append([f"{v}, {m} M", f"{o['begins'] / d['worlds']:.1f}", f"{t['begins'] / d['worlds']:.1f}", speed(o),
                     speed(t), f"{d['separation']['hidden']['auc']:.2f}"])
    return {"head": ["Version, env steps", "Touches of an object per search", "Touches of only the table per search",
                     "Hand speed, before to after touching an object", "Same, touching the table",
                     "Tells object from table (0.5 guess, 1 always)"], "rows": rows}


def objects_figure(tests: dict[int, Path], path: Path) -> None:
    """Successes out of 10 of every training object, near starts and search starts, one column per checkpoint; the
    objects lifted most from near starts on top."""
    kinds = (("near", "hand starts near the object"), ("search", "search start"))
    counts = {(s, m): object_counts(t, s) for s, _ in kinds for m, t in tests.items()}
    names = sorted(counts["near", max(tests)], key=lambda o: (-sum(counts["near", m][o][0] for m in tests), o))
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(12, 11.5), sharey=True)
        for ax, (s, title) in zip(axes, kinds):
            won = np.array([[counts[s, m][o][0] for m in tests] for o in names])
            ax.imshow(won, cmap="Blues", vmin=0, vmax=10, aspect="auto")
            for (i, j), n in np.ndenumerate(won):
                ax.text(j, i, str(n), ha="center", va="center", fontsize=12, color="white" if n > 6 else MARK)
            ax.set_xticks(range(len(tests)), [f"{m} M" for m in tests])
            ax.set_yticks(range(len(names)), [o.replace("_", " ") for o in names])
            ax.grid(False)
            ax.tick_params(length=0)
            ax.set_title(f"{title}\nsuccesses out of 10", loc="left")
        fig.tight_layout()
        save(fig, path)
