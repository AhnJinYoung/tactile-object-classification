"""Figures of the report page's Reports tab (laptop side, CPU): per run version the average return, the reward terms
actually paid, the measured but unrewarded behaviour, per-object lift success and run health, plus one comparison
of the average return across versions. RL-paper style of `progress.py` (grey panels, white grid, smoothed line with
a shaded band, x in million env steps), saved as WebP about 1100 px wide on a white background (the page frames it).

Called by `tacfind.report.versions`; input: metrics rows of a fetched run (`runs/reports/<version>/metrics.jsonl`).
"""

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from tacfind.report.progress import COLORS, STYLE, curve, object_rates, series, smooth  # noqa: E402

BEHAVIOUR = ("rollout/contact_frac", "rollout/grab_frac", "rollout/success_rate", "rollout/objects_touched",
             "rollout/coverage_frac", "rollout/pad_force_over_30n", "rollout/pad_force_over_50n",
             "rollout/penetration_over_5mm", "rollout/penetration_over_10mm")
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
            ax.set_title(keys[i], fontsize=10)
        fig.suptitle(title, fontsize=11, x=0.01, ha="left")
        fig.tight_layout()
        save(fig, path)


def return_figure(runs: dict[str, list[dict]], path: Path, title: str = "Average episode return") -> None:
    """Average return per run: smoothed line, band = smoothed std of episode returns (else of the line itself),
    each line labelled at its end and in the legend."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.4) if len(runs) > 1 else (8, 4.2))
        for (label, rows), color in zip(runs.items(), COLORS):
            x, y = series(rows, "rollout/return")
            _, sd = series(rows, "rollout/return_std")
            curve(ax, x, y, color, label, "average return", sd if len(sd) == len(y) else None)
            if len(runs) > 1 and len(y):
                m = smooth(y, max(3, len(y) // 20))[0]
                ax.annotate(label, (x[-1], m[-1]), xytext=(4, 0), textcoords="offset points", color=color,
                            fontsize=10, fontweight="bold", va="center")
        if len(runs) > 1:
            ax.set_xlim(0, 1.08 * ax.dataLim.intervalx[1])  # room for the end labels
        ax.set_title(title, fontsize=11)
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        save(fig, path)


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
    return_figure({label: rows}, out / files["return"])
    grid(rows, rewards, out / files["rewards"], "Reward terms paid (per-step mean)")
    grid(rows, logged(rows, BEHAVIOUR), out / files["behaviour"], "Measured behaviour (not rewarded)")
    if object_rates(rows):
        objects_figure(rows, out / files["objects"])
    else:
        files.pop("objects")
    grid(rows, logged(rows, HEALTH), out / files["health"], "Health")
    return files
