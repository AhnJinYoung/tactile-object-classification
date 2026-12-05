"""Figures of the report page's Reports tab (laptop side, CPU): per run version the average return, the reward terms
actually paid, the measured but unrewarded behaviour, per-object lift success and run health, plus the all-versions
comparison: the return normalised per version (tendency only) and reward-independent behaviour. RL-paper style of
`progress.py` (grey panels, white grid, smoothed line with a shaded band, x in million env steps), saved as WebP about
1100 px wide on a white background (the page frames it).

Called by `tacfind.report.versions`; input: metrics rows of a fetched run (`runs/reports/<version>/metrics.jsonl`).
"""

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from tacfind.report.progress import COLORS, STYLE, curve, object_rates, series, smooth  # noqa: E402
from tacfind.report.ranking import hold_key, lifted_curve  # noqa: E402

BEHAVIOUR = ("rollout/contact_frac", "rollout/grab_frac", "rollout/success_rate", "rollout/objects_touched",
             "rollout/coverage_frac", "rollout/pad_force_over_30n", "rollout/pad_force_over_50n",
             "rollout/penetration_over_5mm", "rollout/penetration_over_10mm")
FIND = ("rollout/wrong_pick_rate", "rollout/timeout_rate", "rollout/pick_precision", "rollout/chance",
        "rollout/target_touched", "rollout/distractors_released", "rollout/time_to_success", "conf/lift_target",
        "conf/lift_distractor", "conf/touch_target", "conf/touch_distractor", "heldout/success_rate",
        "heldout/wrong_pick_rate", "heldout/pick_precision")  # target finding (env.collect.target): behaviour panels
HEALTH = ("perf/env_steps_per_s", "sim/overflow_worlds", "sim/nefc_max", "ppo/kl", "ppo/entropy", "loss/value")


def save(fig, path: Path) -> None:
    """Write `fig` as a WebP (lossy, quality 85) and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.open(buf).convert("RGB").save(path, "WEBP", quality=85, method=4)


def logged(rows: list[dict], keys: tuple[str, ...] | list[str]) -> list[str]:
    """The keys of `keys` with at least one finite logged value."""
    return [k for k in keys if len(series(rows, k)[1])]


def grid(rows: list[dict], keys: list[str], path: Path, title: str) -> None:
    """One smoothed panel per key, three per row."""
    n = max(1, len(keys))
    cols, nrows = min(3, n), -(-n // 3)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(nrows, cols, figsize=(11, 3.1 * nrows + 0.4), squeeze=False)
        for i, ax in enumerate(axes.flat):
            if i >= len(keys):
                ax.set_visible(False)
                continue
            curve(ax, *series(rows, keys[i]), COLORS[i % len(COLORS)], keys[i], keys[i].split("/")[1])
            ax.set_title(keys[i].replace("heldout/", "zero-shot/"), fontsize=10)  # display name of the split
        fig.suptitle(title, fontsize=11, x=0.01, ha="left")
        fig.tight_layout()
        save(fig, path)


def return_figure(label: str, rows: list[dict], path: Path) -> None:
    """Average return of one version: smoothed line, band = smoothed std of episode returns (else of the line)."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4.2))
        x, y = series(rows, "rollout/return")
        _, sd = series(rows, "rollout/return_std")
        curve(ax, x, y, COLORS[0], label, "average return", sd if len(sd) == len(y) else None)
        ax.set_title("Average episode return", fontsize=11)
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        save(fig, path)


def spread(ys: list[float], lo: float = 0.08, hi: float = 1.0, gap: float = 0.075) -> list[float]:
    """Label heights near `ys` (same order), at least `gap` apart, inside [lo, hi] (lo keeps them off the zero
    line)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out, prev = [0.0] * len(ys), lo - gap
    for i in order:
        out[i] = prev = max(ys[i], prev + gap)
    over = max(0.0, prev - hi)  # pushed above the axis: shift all down, keeping the gaps, but not below lo
    return [max(lo, y - over) for y in out]


def normalised_return(ax, runs: dict[str, list[dict]]) -> None:
    """Smoothed average return of each version divided by its own best smoothed value (an all-zero return stays 0);
    band scaled the same way, clipped to [0, 1]; end labels next to the line ends, spread apart (and off the zero
    line) with short leader lines."""
    ends = []
    for (label, rows), color in zip(runs.items(), COLORS):
        x, y = series(rows, "rollout/return")
        if not len(y):
            continue
        w = max(3, len(y) // 20)
        m, s = smooth(y, w)
        _, sd = series(rows, "rollout/return_std")
        if len(sd) == len(y):
            s = smooth(sd, w)[0]
        scale = m.max() if m.max() > 0 else 1.0
        ax.plot(x, m / scale, color=color, lw=2, label=label)
        ax.fill_between(x, np.clip((m - s) / scale, 0, 1), np.clip((m + s) / scale, 0, 1), color=color, alpha=0.18,
                        lw=0)
        ends.append((label, color, x[-1], float(np.clip(m[-1] / scale, 0, 1))))
    xmax = max((e[2] for e in ends), default=1.0)
    for (label, color, xe, ye), yl in zip(ends, spread([e[3] for e in ends])):
        ax.annotate(label, (xe, ye), xytext=(xe + 0.015 * xmax, yl), textcoords="data", color=color, fontsize=9.5,
                    fontweight="bold", va="center", annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8, "shrinkA": 2, "shrinkB": 2})
    ax.set_xlim(0, xmax * 1.1)  # room for the end labels
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("million steps")
    ax.set_ylabel("average return, share of the version's own best\n(reward scales differ between versions)",
                  fontsize=9)
    ax.set_title("Average return, normalised per version (tendency only)", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=9)


def compare_figures(runs: dict[str, list[dict]], out: Path) -> dict[str, str]:
    """All-versions figures into `out`: the normalised return and the reward-independent behaviour (share of steps
    holding an object off the table, share of steps with a pad on an object, objects lifted at least once), one
    colour per version in both. Returns {figure key: file name}."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.6))
        normalised_return(ax, runs)
        fig.tight_layout()
        save(fig, out / "compare_return.webp")
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
        titles = ("holding an object off the table\n(share of steps: carried when logged, else grab)",
                  "pad on an object (share of steps)", "objects lifted at least once (count)")
        for (label, rows), color in zip(runs.items(), COLORS):
            for ax, key in zip(axes[:2], (hold_key(rows), "rollout/contact_frac")):
                x, y = series(rows, key)
                if len(y):
                    ax.plot(x, smooth(y, max(3, len(y) // 20))[0], color=color, lw=1.8, label=label)
            axes[2].step(*lifted_curve(rows), where="post", color=color, lw=1.8, label=label)
        for ax, title in zip(axes, titles):
            ax.set_title(title, fontsize=9.5)
            ax.set_xlabel("million steps")
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
        handles, labels = axes[2].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save(fig, out / "compare_behaviour.webp")
    return {"return": "compare_return.webp", "behaviour": "compare_behaviour.webp"}


def objects_figure(rows: list[dict], path: Path) -> None:
    """Per-object lift success rate (mean of the logged rates over the whole run), highest first."""
    rates = object_rates(rows)
    names = sorted(rates, key=lambda k: -rates[k][0])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 3.8))
        ax.bar(range(len(names)), [rates[k][0] for k in names], color=COLORS[2])
        ax.set_xticks(range(len(names)), names, rotation=70, fontsize=7)
        ax.set_ylabel("lift success rate")
        ax.set_title("Per-object lift success (mean of the logged rates over the run; 0 = never lifted)", fontsize=10)
        fig.tight_layout()
        save(fig, path)


def version_figures(rows: list[dict], rewards: list[str], label: str, out: Path) -> dict[str, str]:
    """All figures of one version into `out`; returns {figure key: file name} of those written."""
    files = {"return": "return.webp", "rewards": "rewards.webp", "behaviour": "behaviour.webp",
             "objects": "objects.webp", "health": "health.webp"}
    return_figure(label, rows, out / files["return"])
    grid(rows, rewards, out / files["rewards"], "Reward terms paid (per-step mean)")
    find = logged(rows, FIND) if logged(rows, ("rollout/timeout_rate",)) else []  # target-finding runs only
    grid(rows, logged(rows, BEHAVIOUR) + find, out / files["behaviour"], "Measured behaviour (not rewarded)")
    if object_rates(rows):
        objects_figure(rows, out / files["objects"])
    else:
        files.pop("objects")
    grid(rows, logged(rows, HEALTH), out / files["health"], "Health")
    return files
