"""Story blocks of v29 and v30 (`tacfind.report.story`): the large-network chain on YCB split v2. v29 is the blind
pinch-and-lift collector trained from scratch (compared with v12, the same task on the first YCB split), v30 the
perception stage on the frozen v29 collector (compared with v14). Laptop side, CPU (matplotlib, ffmpeg for frames).
Input: `runs/reports/<version>/` (metrics.jsonl, videos/<stage>_<iter>.mp4). Output: story.json and its figures in
`runs/reports/<version>/story/`; captions are the `story/<version>/*` comments of docs/report/notes.yaml.
"""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tacfind.report.perception_figs import library_sizes  # noqa: E402
from tacfind.report.story_run import BIG, REF, RUN, frames_figure, smoothed  # noqa: E402
from tacfind.report.version_figs import save  # noqa: E402

PANELS = (("rollout/success_rate", "success rate", 100, "% of episodes"),
          ("rollout/clamp_frac", "clamp fraction", 100, "% of lifted steps"),
          ("rollout/hold_survived", "holds that survive the shake", 100, "% of started holds"),
          ("rollout/drop_rate", "drop rate", 100, "% of started holds"),
          ("rollout/success_search", "success from search starts", 100, "% of episodes"),
          ("ppo/action_std", "action noise std", 1, "std of the action noise"))
GATE = {"rollout/success_rate": 40, "rollout/clamp_frac": 60}  # end gates of v29, in the panel's unit
N_MEAN = 30  # logged iterations averaged for the table values


def mean_before(rows: list[dict], key: str, step: float, n: int = N_MEAN) -> float:
    """Mean of the last `n` logged values of `key` at or before `step` (env steps)."""
    vals = [r[key] for r in rows if r["step"] <= step and isinstance(r.get(key), (int, float))]
    return float(np.mean(vals[-n:])) if vals else float("nan")


def collector_figure(run: list[dict], ref: list[dict], names: tuple[str, str], path: Path, panels: tuple = PANELS,
                     legend: str = "lower right", x_max: float = 1050) -> None:
    """Up to 2 x 3 `panels` against million env steps (0 to `x_max`), run (orange) and reference (blue), gates of
    `PANELS` dashed; the legend sits at `legend` in the first panel."""
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))
        for ax, (key, title, scale, unit) in zip(axes.flat, panels):
            for rows, name, color in ((ref, names[1], REF), (run, names[0], RUN)):
                x, y = smoothed(rows, key, scale, 25)
                if len(y):
                    ax.plot(x, y, color=color, lw=2.6, label=name)
            if panels is PANELS and key in GATE:
                ax.axhline(GATE[key], color="#262626", ls="--", lw=1.6)
                ax.text(20, GATE[key], f"gate {GATE[key]} %", va="bottom", fontsize=13)
            ax.set_ylim(0, 0.8 if key == "ppo/action_std" else scale)
            ax.set_title(title, loc="left")
            ax.set_ylabel(unit)
            ax.set_xlim(0, x_max)
        for ax in axes.flat[len(panels):]:
            ax.set_visible(False)
        axes[0, 0].legend(loc=legend, frameon=False)
        for ax in axes[1]:
            ax.set_xlabel("million env steps")
        fig.tight_layout()
        save(fig, path)


def collector_table(run: list[dict], ref: list[dict], names: tuple[str, str]) -> dict:
    """Means of the last `N_MEAN` logs at 300 M, 450 M, 700 M and the end of the run, and the reference at its end."""
    fmt = lambda k, v: f"{v:.2f}" if k == "ppo/action_std" else f"{100 * v:.0f} %"  # noqa: E731
    keys = [k for k, *_ in PANELS] + ["rollout/success_pregrasp"]
    points = [(names[0], s) for s in (300e6, 450e6, 700e6)] + [(names[0], run[-1]["step"]), (names[1], ref[-1]["step"])]
    rows = [[n, f"{s / 1e6:.0f} M", *[fmt(k, mean_before(run if n == names[0] else ref, k, s)) for k in keys]]
            for n, s in points]
    return {"head": ["Version", "Env steps", "Success", "Clamp", "Hold survives shake", "Drop rate",
                     "Success, search starts", "Noise std", "Success, pregrasp starts"], "rows": rows}


def hardest_table(run: list[dict], ref: list[dict], names: tuple[str, str], n: int = 6) -> dict:
    """The `n` objects the run lifts least (logged lift rate, mean of the last `N_MEAN` logs), with the reference."""
    end = lambda rows, k: mean_before(rows, k, rows[-1]["step"])  # noqa: E731
    keys = sorted({k for r in run[-N_MEAN:] for k in r if k.startswith("lift_obj/")}, key=lambda k: end(run, k))
    cell = lambda rows, k: f"{100 * v:.0f} %" if np.isfinite(v := end(rows, k)) else "not in its set"  # noqa: E731
    return {"head": ["Object", f"Lift rate, {names[0]}", f"Lift rate, {names[1]}"],
            "rows": [[k.split("/", 1)[1].replace("_", " "), cell(run, k), cell(ref, k)] for k in keys[:n]]}


def build_v29(store: Path, ref_store: Path) -> None:
    """Figures and story.json of v29 from `store` (= runs/reports/v29), compared with v12 in `ref_store`."""
    from tacfind.report.versions import read_run
    rows, ref = read_run(store)["rows"], read_run(ref_store)["rows"]
    names, out = ("v29", "v12"), store / "story"
    per_iter = rows[0]["step"] / (rows[0]["iter"] + 1)
    out.mkdir(parents=True, exist_ok=True)
    collector_figure(rows, ref, names, out / "curves.webp")
    clip = lambda i: store / "videos" / f"collector_{i:05d}.mp4"  # noqa: E731
    m = lambda i: f"{i * per_iter / 1e6:.0f} M"  # noqa: E731
    frames_figure([(clip(0), 4.5, "random start\n0 M, 4.5 s"),
                   (clip(1152), 4.0, f"{m(1152)}, 4.0 s:\nfingers on the\npear, no grasp"),
                   (clip(3072), 3.0, f"{m(3072)}, 3.0 s:\nsmall object\npinched, lifted"),
                   (clip(3072), 8.0, f"{m(3072)}, 8.0 s:\npushes the fallen\npitcher, no grasp"),
                   (clip(3648), 0.5, f"latest {m(3648)},\n0.5 s: pitcher\nlifted by its rim"),
                   (clip(3648), 6.5, f"latest {m(3648)},\n6.5 s: hand closes\nin on the apple"),
                   (clip(3648), 8.5, f"latest {m(3648)},\n8.5 s: small object\npinched, lifted")],
                  out / "frames.webp")
    shutil.copy(clip(1152), out / "v29_302M.mp4")
    sections = [
        {"id": "curves", "heading": "v29 against v12 over training", "figure": "curves.webp"},
        {"id": "numbers", "heading": f"The same numbers (mean of {N_MEAN} logged iterations)",
         "table": collector_table(rows, ref, names)},
        {"id": "objects", "heading": "The objects it lifts least", "table": hardest_table(rows, ref, names)},
        {"id": "frames", "heading": "What the hand does (training videos, three views)", "figure": "frames.webp"},
        {"id": "video", "heading": f"Training video at {m(1152)} (the latest one is in the block below)",
         "video": "v29_302M.mp4"},
        {"id": "evaluation", "heading": "Evaluation"}]
    (out / "story.json").write_text(json.dumps({"sections": sections}, indent=1))


def last_value(rows: list[dict], key: str, n: int = 1) -> float:
    """Mean of the last `n` logged values of `key` (NaN when never logged)."""
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return float(np.mean(vals[-n:])) if vals else float("nan")


def perception_table(run: list[dict], ref: list[dict], names: tuple[str, str]) -> dict:
    """Evaluation of the final matcher: training objects (last iteration) vs zero-shot objects (last probe and mean of
    the last 5 probes), the reference's training / zero-shot values at its end, and the gate."""
    (n_train, n_held), (ref_train, ref_held) = library_sizes(run), library_sizes(ref)
    measures = (("Confidence AUROC, target vs distractor", "conf/auroc_target", "heldout/conf_auroc_target", "0.70"),
                ("Top-1 among the scene's objects", "acc/top1_scene", "heldout/acc_top1_scene", "1.3 x chance"),
                ("Chance among the scene's objects", "acc/chance_scene", "heldout/acc_chance_scene", ""),
                ("Top-1 among the whole library", "acc/top1_library", "heldout/acc_top1_library", ""))
    rows = []
    for label, train, held, gate in measures:
        rows.append([label, f"{last_value(run, train):.3f}", f"{last_value(run, held):.3f}",
                     f"{last_value(run, held, 5):.3f}", f"{last_value(ref, train):.3f}", f"{last_value(ref, held):.3f}",
                     gate])
    ratio = lambda rows_, a, b, n=1: last_value(rows_, a, n) / last_value(rows_, b, n)  # noqa: E731
    rows.append(["Top-1 in the scene / chance", f"{ratio(run, 'acc/top1_scene', 'acc/chance_scene'):.2f}",
                 f"{ratio(run, 'heldout/acc_top1_scene', 'heldout/acc_chance_scene'):.2f}",
                 f"{ratio(run, 'heldout/acc_top1_scene', 'heldout/acc_chance_scene', 5):.2f}",
                 f"{ratio(ref, 'acc/top1_scene', 'acc/chance_scene'):.2f}",
                 f"{ratio(ref, 'heldout/acc_top1_scene', 'heldout/acc_chance_scene'):.2f}", "1.3"])
    rows.append(["Library size (chance of the library top-1)", f"{n_train} (1/{n_train})", f"{n_held} (1/{n_held})",
                 f"{n_held}", f"{ref_train}", f"{ref_held}", ""])
    return {"head": ["Measure", f"{names[0]}, training objects", f"{names[0]}, zero-shot objects (last probe)",
                     f"{names[0]}, zero-shot (mean of last 5 probes)", f"{names[1]}, training objects",
                     f"{names[1]}, zero-shot objects", "Gate"], "rows": rows}


def build_v30(store: Path, ref_store: Path) -> None:
    """Figures and story.json of v30 from `store` (= runs/reports/v30), compared with v14 in `ref_store`."""
    from tacfind.report.versions import read_run
    rows, ref = read_run(store)["rows"], read_run(ref_store)["rows"]
    out = store / "story"
    out.mkdir(parents=True, exist_ok=True)
    clip = store / "videos" / "confidence_00000.mp4"
    frames_figure([(clip, 0.5, "bleach cleanser\n(a distractor):\nconfidence 0.45"),
                   (clip, 3.5, "still on it, 3.5 s:\nconfidence 0.01"),
                   (clip, 8.5, "padlock (the\ntarget) held:\nconfidence 0.87")], out / "frames.webp")
    sections = [
        {"id": "evaluation", "heading": "Evaluation: training vs zero-shot objects",
         "table": perception_table(rows, ref, ("v30", "v14"))},
        {"id": "frames", "heading": "What the matcher says while the frozen v29 collector touches (three views)",
         "figure": "frames.webp"}]
    (out / "story.json").write_text(json.dumps({"sections": sections}, indent=1))
