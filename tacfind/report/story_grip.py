"""Story block of v35 (`tacfind.report.story`): the firm-grip collector with the 8 M network, compared with v29 (the
same task and objects, lift reward without grip quality). Interim: it can be rebuilt while the run trains. Laptop side,
CPU (matplotlib, ffmpeg for frames). Input: `runs/reports/<version>/metrics.jsonl` (v35, v29, v10) and, for v35,
`milestones/<M>M/` (evaluation and failure json of the checkpoint at M million env steps) with `milestones/v35_<M>M.mp4`.
Output: story.json, figures and videos in `runs/reports/v35/story/`; captions are the `story/v35/*` comments of
docs/report/notes.yaml.
"""

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tacfind.report.story_run import BIG, frames_figure, smoothed  # noqa: E402
from tacfind.report.story_ycb import N_MEAN, collector_figure, mean_before  # noqa: E402
from tacfind.report.version_figs import save  # noqa: E402

PANELS = (("rollout/success_search", "success from search starts", 100, "% of episodes"),
          ("rollout/success_pregrasp", "success starting near an object", 100, "% of episodes"),
          ("rollout/first_touch_within_5s_search", "search: touch within 5 s", 100, "% of episodes"),
          ("rollout/idle_frac", "hand high, touching nothing", 100, "% of steps"),
          ("rollout/grip_quality", "grip quality g (only v35 logs it)", 1, "g while carrying, 0 to 1"),
          ("rollout/grip_firm_frac", "firm grip, g >= 0.6 (only v35)", 100, "% of carrying time"))
# Measured with tacfind.diagnostics.grip_check on the render server (near-object starts, no loose starts, finger
# friction 0.6-1.0, sampled actions); its logs are not among the fetched files, so the printed values stand here.
GRIP_TEST = {"head": ["Measure", "v35 at 128 M", "v35 at 201 M", "v35 at 402 M", "v35 at 503 M", "v35 at 629 M",
                      "v29 finished (1000 M)"], "rows": [
    ["Grip quality g, mean while carrying (0 to 1)", "0.53", "0.51", "0.52", "0.53", "0.54", "0.43"],
    ["Carrying time with a firm grip (g >= 0.6)", "43 %", "42 %", "42 %", "44 %", "45 %", "30 %"],
    ["Object turns or shifts in the hand within 1 s", "17 %", "18 %", "18 %", "13 %", "27 %", "46 %"],
    ["Success", "66 %", "69 %", "77 %", "76 %", "80 %", "92 %"],
    ["Largest pad force, median (limit set for the real hand: 16 N)", "26 N", "25 N", "28 N", "29 N", "23 N", "18 N"]]}
FAILURES = ("never touched", "touched, never clamped or carried", "clamped, hold never started",
            "carried without a clamp", "hold dropped", "timeout mid-hold")  # order of the scene table
SCENE_HEAD = ["Episodes", "Success", "Never touches an object", "Touches, never grips", "Grips, never lifts and holds",
              "Lifts without a proper grip", "Lifts, then drops", "Still holding when time is up"]
VIEWS = ("overview", "side", "hand", "grasp")
CLIP_VIEWS = (0, 40, 1920, 400)  # the four camera views of a milestone video, between its title and its status lines


def page_video(src: Path, dst: Path) -> None:
    """Smaller copy of a milestone video (1440 px wide, about a quarter of the size; the page may hold 256 MiB in all)."""
    if not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", "scale=1440:-2", "-c:v", "libx264", "-crf", "36",
                        "-preset", "slow", "-an", "-movflags", "+faststart", dst], check=True)


def milestones(store: Path) -> list[int]:
    """Million env steps of the fetched milestones, ascending."""
    return sorted(int(p.name[:-1]) for p in (store / "milestones").glob("*M") if p.is_dir())


def object_counts(store: Path, m: int, start: str) -> tuple[int, int]:
    """(successes, attempts) over the 30 training objects at `m` M steps; `start`: "near" or "search"."""
    objects = [o for part in (0, 1) for o in json.loads(
        (store / "milestones" / f"{m}M" / f"{start}{m}_{part}" / "results_train.json").read_text())["objects"]]
    return sum(o["successes"] for o in objects), sum(o["attempts"] for o in objects)


def scene_counts(store: Path, m: int, start: str) -> dict:
    """{"episodes", "failures", "types": {failure type: episodes}} of the scenes with several objects."""
    return json.loads((store / "milestones" / f"{m}M" / f"fail_{start}{m}" / "clutter_failures_train.json")
                      .read_text())[0]


def object_table(store: Path) -> dict:
    """Successes per milestone with one object on the table, from both kinds of start."""
    rows = [[f"{m} M", *["{} of {}".format(*object_counts(store, m, s)) for s in ("near", "search")]]
            for m in milestones(store)]
    return {"head": ["Env steps", "Success, hand starts near the object", "Success, search start"], "rows": rows}


def scene_row(label: str, c: dict) -> list:
    """Row of `SCENE_HEAD` counts, after `label`, from the counts `c` of one failure file (`scene_counts`)."""
    unknown = c["types"].keys() - set(FAILURES)
    if unknown:
        raise ValueError(f"{label}: failure types without a column: {sorted(unknown)}")
    return [label, c["episodes"], c["episodes"] - c["failures"], *[c["types"].get(k, 0) for k in FAILURES]]


def scene_table(store: Path) -> dict:
    """How the episodes in scenes with several objects end, per start and milestone (counts)."""
    return {"head": ["Env steps, start", *SCENE_HEAD],
            "rows": [scene_row(f"{m} M, {label}", scene_counts(store, m, start))
                     for start, label in (("search", "search start"), ("near", "start near an object"))
                     for m in milestones(store)]}


def cell(v: float, scale: float) -> str:
    """Table text of a logged value: "0.52" at scale 1, "52 %" at scale 100, "not logged" for NaN."""
    return "not logged" if v != v else f"{v:.2f}" if scale == 1 else f"{100 * v:.0f} %"


def step_table(run: list[dict], ref: list[dict], names: tuple[str, str]) -> dict:
    """`PANELS` of run and reference at the run's last step, and the reference at its end (mean of `N_MEAN` logs)."""
    points = [(names[0], run, run[-1]["step"]), (names[1], ref, run[-1]["step"]), (names[1], ref, ref[-1]["step"])]
    return {"head": ["Version, env steps", "Success, search starts", "Success, near an object",
                     "Search: touch within 5 s", "Hand high, touching nothing", "Grip quality g", "Firm grip"],
            "rows": [[f"{n}, {s / 1e6:.0f} M", *[cell(mean_before(rows, k, s), scale) for k, _, scale, _ in PANELS]]
                     for n, rows, s in points]}


def hover_figure(rows: list[dict], path: Path) -> None:
    """Near-start share, hovering and search success of v10 (`rows`) on one step axis."""
    lines = (("rollout/p_pregrasp", "episodes that start near an object", "#4d4d4d", "--"),
             ("rollout/idle_frac", "time the hand is high, touching nothing", "#8e44ad", "-"),
             ("rollout/success_search", "success from search starts", "#2e8b57", "-"))
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(12, 5))
        for key, label, color, style in lines:
            ax.plot(*smoothed(rows, key, 100, 10), style, color=color, lw=2.8, label=label)
        ax.set(xlim=(0, rows[-1]["step"] / 1e6), ylim=(0, 100), xlabel="million env steps", ylabel="%")
        fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        save(fig, path)


def build_v35(store: Path, ref_store: Path) -> None:
    """Figures, videos and story.json of v35 from `store` (= runs/reports/v35), compared with v29 in `ref_store`."""
    from tacfind.report.versions import read_run
    run, ref, names = read_run(store), read_run(ref_store)["rows"], ("v35", "v29")
    rows, out = run["rows"], store / "story"
    out.mkdir(parents=True, exist_ok=True)
    collector_figure(rows, ref, names, out / "curves.webp", PANELS, "upper left")
    hover_figure(read_run(store.parent / "v10")["rows"], out / "v10_hover.webp")
    clip = lambda m: store / "milestones" / f"v35_{m}M.mp4"  # noqa: E731
    frames_figure([(clip(100), 12, "100 M, search,\n12 s: high up,\nfar from the\nobjects"),
                   (clip(201), 52, "201 M, search,\n12 s: slides low\npast the table\nedge"),
                   (clip(352), 12, "352 M, search,\n12 s: has risen\nand drifted off"),
                   (clip(402), 33, "402 M, search,\n14 s: still low,\nnext to the mug,\nno grip"),
                   (clip(503), 34, "503 M, the same\nscene, 14 s:\nhas lifted\nthe mug"),
                   (clip(629), 106, "629 M, search,\n6 s: open hand\nabove a toy\npart, no grip"),
                   (clip(629), 124, "629 M, search,\n4 s: has lifted\nthe soup can"),
                   (clip(352), 148, "352 M, start\nnear the drill:\ngripped, lifted")],
                  out / "frames.webp", box=CLIP_VIEWS, views=VIEWS)
    sections = [
        {"id": "result", "heading": "Result: finished, but the policy collapsed after 949 M env steps",
         "table": step_table(rows, ref, names)},
        {"id": "curves", "heading": "v35 against v29 over training", "figure": "curves.webp"},
        {"id": "grip", "heading": "The same grip test for both", "table": GRIP_TEST},
        {"id": "objects", "heading": "Checkpoints: 30 training objects, 10 attempts each", "table": object_table(store)},
        {"id": "scenes", "heading": "Checkpoints: scenes with several objects", "table": scene_table(store)},
        {"id": "frames", "heading": "What the hand does (four cameras)", "figure": "frames.webp"}]
    for m in reversed(milestones(store)):  # newest first; the page puts the videos on top
        page_video(clip(m), out / clip(m).name)
        sections.append({"id": f"video/{m}", "heading": f"Video at {m} M steps", "video": clip(m).name})
    sections.append({"id": "why", "heading": "Why it searched so late: measured"})
    sections.append({"id": "causes", "heading": "Why it searched so late: likely causes, not proven"})
    sections.append({"id": "hover", "heading": "Likely cause: starts near an object teach the hand to hover (v10)",
                     "figure": "v10_hover.webp"})
    sections.append({"id": "next", "heading": "What we changed at 425 M steps"})
    (out / "story.json").write_text(json.dumps({"sections": sections}, indent=1))
