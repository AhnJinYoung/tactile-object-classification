"""Perception figures of a version's report (Reports tab) for runs that train the target encoder and the point
transformer with a frozen actor (stage 1/2: rows with `acc/top1_scene`). They replace the rollout figures (return,
reward terms, behaviour, lift success), which only describe the frozen actor. Same style as `version_figs`:
training curves smoothed with a band, the zero-shot probe (every 10 iterations) as dots and a dashed line, chance as a
thin grey line, the stage boundary dotted; measured recognition kept apart from the losses.

Input: metrics rows of `runs/reports/<version>/metrics.jsonl`; output: WebP files in the version's figures folder.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tacfind.report.progress import COLORS, STYLE, curve, series
from tacfind.report.version_figs import HEALTH, grid, logged, save

BINS = ("0-1s", "1-3s", "3-5s", "5s+")  # contact-time bins of `ctime/*`
TRAIN, HELD = COLORS[0], COLORS[1]


def is_perception(rows: list[dict]) -> bool:
    """Whether the run logs recognition metrics (a perception stage)."""
    return any("acc/top1_scene" in r for r in rows)


def last_mean(rows: list[dict], key: str, n: int = 10) -> float | None:
    """Mean of the last `n` finite logs of `key` (None when never logged)."""
    _, v = series(rows, key)
    return float(v[-n:].mean()) if len(v) else None


def library_sizes(rows: list[dict]) -> tuple[int, int]:
    """(training library, zero-shot library) object counts, from the per-object touch shares logged."""
    keys = {k for r in rows for k in r}
    return sum(k.startswith("data_obj/") for k in keys), sum(k.startswith("heldout_obj/") for k in keys)


def stages(ax, rows: list[dict]) -> None:
    """Dotted vertical line and label at every stage change."""
    for a, b in zip(rows, rows[1:]):
        if a.get("stage") != b.get("stage"):
            ax.axvline(b["step"] / 1e6, color="#606060", ls=":", lw=1)
            ax.text(b["step"] / 1e6, 1.0, f" {b['stage']}", transform=ax.get_xaxis_transform(), fontsize=8,
                    va="top", color="#404040")


def pair(ax, rows: list[dict], train: str, held: str | None, ylabel: str) -> None:
    """Training curve (smoothed, band) and zero-shot probe points of one measure."""
    curve(ax, *series(rows, train), TRAIN, "training objects", ylabel)
    x, y = series(rows, held) if held else (np.zeros(0), np.zeros(0))
    if len(y):
        ax.plot(x, y, color=HELD, ls="--", marker="o", ms=3.5, lw=1.4, label="zero-shot objects (probe)")
    stages(ax, rows)


def chance(ax, value: float | None, label: str, below: bool = False) -> None:
    """Thin grey chance line, labelled at its left end (above it, or below it with `below`)."""
    if value is not None and math.isfinite(value):
        ax.axhline(value, color="#7a7a7a", lw=1)
        ax.text(0.01, value, f" {label}", transform=ax.get_yaxis_transform(), fontsize=8,
                va="top" if below else "bottom", color="#505050")


def panels(n: int, height: float = 3.6):
    """A row of `n` panels in the report style."""
    fig, axes = plt.subplots(1, n, figsize=(11, height), squeeze=False)
    return fig, axes[0]


def recognition(rows: list[dict], path: Path) -> None:
    """Top-1 among the scene's objects and among the whole library, training vs zero-shot, with chance."""
    n_train, n_held = library_sizes(rows)
    with plt.rc_context(STYLE):
        fig, (a, b) = panels(2, 4.0)
        pair(a, rows, "acc/top1_scene", "heldout/acc_top1_scene", "top-1 accuracy")
        chance(a, last_mean(rows, "acc/chance_scene"), "chance (1 / objects in the scene)")
        a.set_title("Which object in the scene was touched (top-1 among the scene's objects)", fontsize=9.5)
        pair(b, rows, "acc/top1_library", "heldout/acc_top1_library", "top-1 accuracy")
        chance(b, 1 / n_train if n_train else None, f"chance, training library (1/{n_train})", below=True)
        chance(b, 1 / n_held if n_held else None, f"chance, zero-shot library (1/{n_held})")
        b.set_title("Which object in the library (top-1 among all objects of the split)", fontsize=9.5)
        for ax in (a, b):
            ax.set_ylim(0, 1)
        a.legend(loc="lower right", frameon=False, fontsize=8.5)
        fig.tight_layout()
        save(fig, path)


def losses(rows: list[dict], path: Path) -> None:
    """Training losses (and the zero-shot probe's where logged)."""
    keys = [k for k in (("loss/contrastive", "heldout/loss_contrastive"), ("loss/uniform", None),
                        ("loss/confidence", "heldout/loss_confidence")) if len(series(rows, k[0])[1])]
    with plt.rc_context(STYLE):
        fig, axes = panels(max(1, len(keys)), 3.4)
        for ax, (train, held) in zip(axes, keys):
            pair(ax, rows, train, held, "loss")
            ax.set_title(train, fontsize=10)
        axes[0].legend(loc="upper right", frameon=False, fontsize=8.5)
        fig.suptitle("Losses (lower is better; uniform: spread of the embeddings, more negative is more spread)",
                     fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        save(fig, path)


def confidence(rows: list[dict], path: Path) -> None:
    """AUROC of the confidence head (target vs distractor touches) and its mean prediction against the label mean."""
    with plt.rc_context(STYLE):
        fig, (a, b) = panels(2, 3.8)
        pair(a, rows, "conf/auroc_target", "heldout/conf_auroc_target", "AUROC")
        chance(a, 0.5, "chance (0.5)")
        a.set_ylim(0.3, 1)
        a.set_title("Confidence: target vs distractor touches (AUROC)", fontsize=9.5)
        curve(b, *series(rows, "conf/pred_mean"), TRAIN, "predicted mean (training)", "share")
        curve(b, *series(rows, "conf/gt_mean"), COLORS[2], "label mean (training)", "share")
        for key, color, label in (("heldout/conf_pred_mean", TRAIN, "predicted mean (zero-shot)"),
                                  ("heldout/conf_gt_mean", COLORS[2], "label mean (zero-shot)")):
            x, y = series(rows, key)
            if len(y):
                b.plot(x, y, color=color, ls="--", marker="o", ms=3, lw=1.2, label=label)
        stages(b, rows)
        b.set_ylim(0, 1)
        b.set_title("Predicted confidence vs label (share of touches on the target)", fontsize=9.5)
        a.legend(loc="lower right", frameon=False, fontsize=8.5)
        b.legend(loc="upper right", frameon=False, fontsize=8)
        fig.tight_layout()
        save(fig, path)


def touches(rows: list[dict], path: Path) -> None:
    """Share of touched windows per object (training: mean of the last 10 logs; zero-shot: last probe), rarest
    first, with the uniform share as a line. Per-object recognition accuracy is not logged by these runs."""
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [2.4, 1]})
        for ax, prefix, color, title in ((a, "data_obj/", TRAIN, "Training objects"),
                                         (b, "heldout_obj/", HELD, "Zero-shot (probe)")):
            names = sorted({k for r in rows for k in r if k.startswith(prefix)})
            share = {k.split("/", 1)[1]: last_mean(rows, k, 10 if prefix == "data_obj/" else 1) or 0.0 for k in names}
            order = sorted(share, key=share.get)
            ax.bar(range(len(order)), [share[k] for k in order], color=color)
            ax.set_xticks(range(len(order)), [k.replace("_", " ") for k in order], rotation=75, fontsize=7)
            if order:
                chance(ax, 1 / len(order), "uniform")
            ax.set_ylabel("share of touched windows")
            ax.set_title(f"{title}: touch data per object, rarest first", fontsize=9.5)
        fig.tight_layout()
        save(fig, path)


def contact_time(rows: list[dict], path: Path) -> None:
    """Library top-1 and AUROC by how long the hand had been in contact (training: last 10 logs; zero-shot: last
    probe)."""
    with plt.rc_context(STYLE):
        fig, axes = panels(2, 3.6)
        for ax, metric, ylabel, base in ((axes[0], "top1_library", "top-1 among the library", None),
                                         (axes[1], "auroc", "AUROC target vs distractor", 0.5)):
            train = [last_mean(rows, f"ctime/{metric}_{b}") for b in BINS]
            held = [last_mean(rows, f"heldout/ctime_{metric}_{b}", 1) for b in BINS]
            x = np.arange(len(BINS))
            ax.bar(x - 0.2, [v or 0 for v in train], 0.4, color=TRAIN, label="training objects")
            ax.bar(x + 0.2, [v or 0 for v in held], 0.4, color=HELD, label="zero-shot objects")
            ax.set_xticks(x, [f"contact {b}" for b in BINS])
            ax.set_ylabel(ylabel)
            chance(ax, base, "chance")
            ax.set_ylim(0, 1.3 * max([v or 0 for v in train + held] + [base or 0]))  # room for the legend
            ax.set_title(f"{ylabel} by contact time", fontsize=9.5)
        axes[0].legend(loc="upper left", frameon=False, fontsize=8.5)
        fig.tight_layout()
        save(fig, path)


def perception_figures(rows: list[dict], out: Path) -> dict[str, str]:
    """All perception figures of one version into `out` (plus health); returns {figure key: file name}."""
    files = {"recognition": "recognition.webp", "losses": "losses.webp", "confidence": "confidence.webp",
             "touches": "touches.webp", "ctime": "ctime.webp", "health": "health.webp"}
    recognition(rows, out / files["recognition"])
    losses(rows, out / files["losses"])
    confidence(rows, out / files["confidence"])
    touches(rows, out / files["touches"])
    contact_time(rows, out / files["ctime"])
    grid(rows, logged(rows, HEALTH), out / files["health"], "Health")
    return files


def perception_summary(rows: list[dict]) -> dict:
    """Latest values (training: mean of the last 10 logs; zero-shot: last probe) and a one-line summary."""
    n_train, n_held = library_sizes(rows)
    f = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
    v = {"scene": last_mean(rows, "acc/top1_scene"), "sceneHeld": last_mean(rows, "heldout/acc_top1_scene", 1),
         "chance": last_mean(rows, "acc/chance_scene"), "library": last_mean(rows, "acc/top1_library"),
         "libraryHeld": last_mean(rows, "heldout/acc_top1_library", 1), "auroc": last_mean(rows, "conf/auroc_target"),
         "aurocHeld": last_mean(rows, "heldout/conf_auroc_target", 1), "nTrain": n_train, "nHeld": n_held}
    lib_chance = f"{1 / n_train:.3f} / {1 / n_held:.3f}" if n_train and n_held else "n/a"
    v["line"] = (f"Latest (training: mean of the last 10 logs / zero-shot: last probe): top-1 in the scene "
                 f"{f(v['scene'])} / {f(v['sceneHeld'])} (chance {f(v['chance'])}); top-1 in the library "
                 f"{f(v['library'])} / {f(v['libraryHeld'])} (chance {lib_chance}); confidence AUROC target vs "
                 f"distractor {f(v['auroc'])} / {f(v['aurocHeld'])} (chance 0.50).")
    return v
