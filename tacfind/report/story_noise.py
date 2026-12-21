"""Story block of v24e (`tacfind.report.story`): a run whose learned action noise grew until the policy fell apart.
Laptop side, CPU (matplotlib, ffmpeg for the frames). Input: `runs/reports/v24e/` (metrics.jsonl, whose last line may
be cut off, summary.json with the final iteration's values, videos/collector_<iter>.mp4). Output: story.json and its
figures in `runs/reports/v24e/story/`; captions are the `story/v24e/*` comments of docs/report/notes.yaml.
"""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tacfind.report.story_run import BIG, RUN, frames_figure, smoothed  # noqa: E402
from tacfind.report.version_figs import save  # noqa: E402

PANELS = (("rollout/success_rate", "success rate", 100, "% of episodes"),
          ("ppo/action_std", "action noise std (log scale)", 1, "std of the action noise"),
          ("rollout/clamp_frac", "clamp fraction", 100, "% of lifted steps"),
          ("rollout/drop_rate", "drop rate", 100, "% of holds dropped"))
GATE = {"rollout/success_rate": 40, "rollout/clamp_frac": 60}  # end gates of v24d / v24e, in the panel's unit
PEAK = "#bfe3c0"  # shaded best period


def window_mean(rows: list[dict], key: str, first: int, last: int) -> float:
    """Mean of `key` over the logs of iterations first..last (inclusive)."""
    vals = [r[key] for r in rows if first <= r["iter"] <= last and isinstance(r.get(key), (int, float))]
    return float(np.mean(vals)) if vals else float("nan")


def noise_figure(rows: list[dict], final: dict, peak: tuple[float, float], path: Path) -> None:
    """2 x 2 panels of `PANELS` against million env steps: smoothed line, the best period shaded, the gate as a dashed
    line, and the final iteration from summary.json (logged after the metrics file was cut off) as an X."""
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
        for ax, (key, title, scale, unit) in zip(axes.flat, PANELS):
            ax.axvspan(*peak, color=PEAK, alpha=0.7, lw=0)
            x, y = smoothed(rows, key, scale, 25)
            ax.plot(x, y, color=RUN, lw=2.6)
            if isinstance(final.get(key), (int, float)):
                ax.plot(final["step"] / 1e6, final[key] * scale, marker="X", ms=13, color=RUN, mec="white")
            if key in GATE:
                ax.axhline(GATE[key], color="#262626", ls="--", lw=1.6)
                ax.text(20, GATE[key], f"gate {GATE[key]} %", va="bottom", fontsize=13)
            if key == "ppo/action_std":
                ax.set_yscale("log")
                ax.axhline(0.37, color="#257de0", ls="--", lw=1.6)
                ax.text(20, 0.4, "start value 0.37 = the cap in v24d / v29", va="bottom", fontsize=12,
                        color="#257de0")
            else:
                ax.set_ylim(0, 100 if key != "rollout/success_rate" else 45)
            ax.set_title(title, loc="left")
            ax.set_ylabel(unit)
            ax.set_xlim(0, 1050)
        axes[0, 0].text(sum(peak) / 2, 30, "best\nperiod", ha="center", fontsize=12, color="#2b6e2d")
        for ax in axes[1]:
            ax.set_xlabel("million env steps")
        fig.tight_layout()
        save(fig, path)


def numbers_table(rows: list[dict], final: dict) -> dict:
    """Means over 100-iteration windows of success, noise std, clamp and drop, plus the final iteration."""
    keys = [k for k, *_ in PANELS]
    per_iter = rows[0]["step"] / (rows[0]["iter"] + 1)
    last = rows[-1]["iter"]
    spans = [(0, 99), (400, 499), (1000, 1099), (2000, 2099), (2400, 2499), (last - 99, last)]
    fmt = lambda k, v: f"{v:.2f}" if k == "ppo/action_std" else f"{100 * v:.1f} %"  # noqa: E731
    out = [[f"{a}-{b}", f"{(a + 1) * per_iter / 1e6:.0f}-{(b + 1) * per_iter / 1e6:.0f} M",
            *[fmt(k, window_mean(rows, k, a, b)) for k in keys]] for a, b in spans]
    out.append([f"{final['iter']} (final, one iteration)", f"{final['step'] / 1e6:.0f} M",
                *[fmt(k, final[k]) for k in keys]])
    return {"head": ["Iterations", "Env steps", "Success", "Noise std", "Clamp", "Drop rate"], "rows": out}


def build_v24e(store: Path) -> None:
    """Figures and story.json of v24e from `store` (= runs/reports/v24e)."""
    from tacfind.report.versions import read_run
    run, out = read_run(store), store / "story"
    rows, final = run["rows"], run["summary"]["stages"]["collector"]
    per_iter = rows[0]["step"] / (rows[0]["iter"] + 1)
    out.mkdir(parents=True, exist_ok=True)
    noise_figure(rows, final, (200 * per_iter / 1e6, 700 * per_iter / 1e6), out / "curves.webp")
    clip = lambda i: store / "videos" / f"collector_{i:05d}.mp4"  # noqa: E731
    m = lambda i: f"{i * per_iter / 1e6:.0f} M"  # noqa: E731
    frames_figure([(clip(0), 3.0, "random start\n0 M steps"),
                   (clip(480), 1.2, f"best period\n{m(480)}, 1.2 s:\ncloses on headset"),
                   (clip(480), 3.0, f"best period\n{m(480)}, 3.0 s:\nheadset lifted"),
                   (clip(576), 2.0, f"best period\n{m(576)}, 2.0 s:\nfingers on bag,\nno grasp"),
                   (clip(2400), 5.0, f"collapse\n{m(2400)}, 5.0 s:\narm off the table"),
                   (clip(3720), 2.0, f"latest\n{m(3720)}, 2.0 s:\narm folded"),
                   (clip(3720), 5.0, f"latest\n{m(3720)}, 5.0 s:\nhand far away")], out / "frames.webp")
    shutil.copy(clip(480), out / "v24e_best_period.mp4")
    sections = [
        {"id": "curves", "heading": "Success, action noise, clamp and drops over training", "figure": "curves.webp"},
        {"id": "numbers", "heading": "The same numbers, averaged over 100 iterations",
         "table": numbers_table(rows, final)},
        {"id": "frames", "heading": "What the hand does (training videos, three views)", "figure": "frames.webp"},
        {"id": "video", "heading": f"Training video from the best period ({m(480)})", "video": "v24e_best_period.mp4"},
        {"id": "evaluation", "heading": "Evaluation"},
        {"id": "followup", "heading": "What changed after v24e"}]
    (out / "story.json").write_text(json.dumps({"sections": sections}, indent=1))
