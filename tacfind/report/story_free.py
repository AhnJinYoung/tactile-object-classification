"""Story blocks of v36b and v36a (`tacfind.report.story`): the collectors with looser hand rules, v36b from random
weights and v36a from v29's weights, compared with v29. Laptop side, CPU (matplotlib, ffmpeg for frames).
Input: `runs/reports/<version>/metrics.jsonl` (v36b, v36a, v35, v29), `milestones/<version>_<M>M.mp4` and, for v36b,
`tests/`: gc_*.log (tacfind.diagnostics.grip_check), near_* / search_* / v29_* (evaluation json), *fail* (failure json).
A section whose files are missing is left out. Output: story.json, figures and videos in
`runs/reports/<version>/story/`; captions are the `story/<version>/*` comments of docs/report/notes.yaml.
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tacfind.report.story_grip import CLIP_VIEWS, SCENE_HEAD, VIEWS, cell, page_video, scene_row  # noqa: E402
from tacfind.report.story_run import BIG, REF, RUN, frames_figure  # noqa: E402
from tacfind.report.story_ycb import N_MEAN, collector_figure, mean_before  # noqa: E402
from tacfind.report.version_figs import save  # noqa: E402

# Moments of the v36b video: (s, label). It opens with the uncut search scenes, 20 s each.
FRAMES = ((12, "search scene 1:\ncarries the clamp"), (44, "search scene 3:\ncarries the golf ball"),
          (76, "search scene 4:\ncarries a toy part"), (163.5, "failed search:\npushes, no lift"),
          (240.4, "spray bottle,\nlifted"), (247.5, "skillet lid,\nlifted"), (268.4, "power drill,\nlifted"))
V35_STEP = 944e6  # env steps at which v35 is compared: before its success fell to 0
MEASURES = (("rollout/success_search", "success from search starts", 100, "% of episodes"),
            ("rollout/success_pregrasp", "success starting near an object", 100, "% of episodes"),
            ("rollout/first_touch_within_5s_search", "search: touch within 5 s", 100, "% of episodes"),
            ("rollout/grip_quality", "grip quality g", 1, "g while carrying, 0 to 1"),
            ("rollout/grip_firm_frac", "firm grip, g >= 0.6", 100, "% of carrying time"),
            ("rollout/pose_odd_frac", "odd hand pose", 100, "% of steps"))
ONLY_RUN = 3  # MEASURES from here on are not logged by v29
GRIP_LOGS = (("gc_own", "v36b, new grip rule"), ("gc_old", "v36b, old thumb-pinch rule and force limits"),
             ("gc_v29s", "v29, new grip rule"))
GRIP_ROWS = (("success", "Success", "%"), ("g", "Grip quality g, mean while carrying (0 to 1)", ""),
             ("firm", "Carrying time with a firm grip (g >= 0.6)", "%"),
             ("moved", "Object turns or shifts in the hand within 1 s", "%"),
             ("dropped", "Object is dropped within 1 s", "%"), ("pad_max", "Largest pad force, median", "N"),
             ("odd", "Steps with an odd hand pose", "%"),
             ("nonpalmar", "Share of the force from the sides and backs of the hand", "%"))
SCENE_FILES = (("fail_search", "v36b, search start"), ("v29_fail", "v29, search start"),
               ("fail_near", "v36b, start near an object"))


def grip_log(text: str) -> dict[str, float]:
    """Measures of one `grip_check.table` printout, keys as in `GRIP_ROWS` (shares 0-1, N); NaN when not printed."""
    num = r"(\d+\.\d+)"
    patterns = {"success": rf"episodes, success {num}", "g": rf"g while carried: mean {num}",
                "firm": rf"g while carried: .*>= 0\.6: {num}", "moved": rf"label shares .*moved {num}",
                "dropped": rf"label shares .*dropped {num}",
                "pad_max": rf"(?m)^pad_max .*\| +\S+ +\S+ +{num} +\S+ +\S+$",  # third of the percentiles 5 25 50 75 95
                "odd": rf"odd posture {num}", "nonpalmar": rf"non-palmar force share {num}"}
    found = {k: re.search(p, text) for k, p in patterns.items()}
    return {k: float(m[1]) if m else float("nan") for k, m in found.items()}


def grip_table(tests: Path) -> dict:
    """The grip tests side by side, one column per log of `GRIP_LOGS` that exists."""
    logs = [(label, grip_log((tests / f"{f}.log").read_text())) for f, label in GRIP_LOGS
            if (tests / f"{f}.log").is_file()]
    show = lambda v, unit: f"{v:.0f} N" if unit == "N" and v == v else cell(v, 100 if unit == "%" else 1)  # noqa: E731
    return {"head": ["Measure", *[label for label, _ in logs]],
            "rows": [[text, *[show(x[k], unit) for _, x in logs]] for k, text, unit in GRIP_ROWS]}


def rollout_table(points: list[tuple[str, list[dict], float]]) -> dict:
    """`MEASURES` of (label, metrics rows, env step) per row: mean of the last `N_MEAN` logs up to the step."""
    return {"head": ["Version, env steps", "Success, search starts", "Success, near an object",
                     "Search: touch within 5 s", "Grip quality g", "Firm grip", "Odd hand pose"],
            "rows": [[label, *[cell(mean_before(rows, k, s), scale) for k, _, scale, _ in MEASURES]]
                     for label, rows, s in points]}


def end_point(name: str, rows: list[dict], step: float = float("inf"), remark: str = "") -> tuple:
    """`rollout_table` point of a version at `step`, or at its last log when that comes first."""
    step = min(step, rows[-1]["step"])
    return f"{name}, {step / 1e6:.0f} M{remark}", rows, step


def object_counts(tests: Path, prefix: str) -> dict[str, tuple[int, int]]:
    """{object: (successes, attempts)} summed over the parts `prefix`_1 and _2; empty unless both exist."""
    files, counts = [tests / f"{prefix}_{p}" / "results_train.json" for p in (1, 2)], {}
    if all(f.is_file() for f in files):
        for o in (o for f in files for o in json.loads(f.read_text())["objects"]):
            won, tried = counts.get(o["object"], (0, 0))
            counts[o["object"]] = won + o["successes"], tried + o["attempts"]
    return counts


def objects_figure(counts: dict[str, dict], path: Path) -> None:
    """Successes per object, v36b (dot) and v29 (ring), near and search starts side by side; the objects v36b gains
    most on (both starts together) on top. `counts`: {"near" | "search" | "v29_near" | "v29_search": object_counts}."""
    won = lambda k, o: counts[k].get(o, (0, 0))[0]  # noqa: E731
    gain = lambda o: sum(won(s, o) - won(f"v29_{s}", o) for s in ("near", "search"))  # noqa: E731
    objects = sorted(counts["near"], key=lambda o: (gain(o), o))
    y = range(len(objects))
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(13, 0.36 * len(objects) + 1.8), sharey=True)
        for ax, start, title in zip(axes, ("near", "search"), ("hand starts near the object", "search start")):
            new, old = [won(start, o) for o in objects], [won(f"v29_{start}", o) for o in objects]
            ax.hlines(y, old, new, color="#bdbdbd", lw=3, zorder=1)
            ax.scatter(old, y, s=130, facecolors="white", edgecolors=REF, linewidths=2.6, label="v29", zorder=2)
            ax.scatter(new, y, s=50, color=RUN, label="v36b", zorder=3)
            ax.set_title(title, loc="left")
            ax.set(xlim=(-0.5, 10.5), xticks=range(0, 11, 2), ylim=(-0.7, len(objects) - 0.3),
                   xlabel="successes of 10 attempts")
        axes[0].set_yticks(y, [o.replace("_", " ") for o in objects])
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        save(fig, path)


def totals_table(counts: dict[str, dict]) -> dict:
    """All objects together, per version and start (`counts` as in `objects_figure`)."""
    total = lambda k: "{} of {}".format(*map(sum, zip(*counts[k].values())))  # noqa: E731
    return {"head": ["Version", "Success, hand starts near the object", "Success, search start"],
            "rows": [[v, total(f"{p}near"), total(f"{p}search")] for v, p in (("v36b", ""), ("v29", "v29_"))]}


def scenes(tests: Path) -> dict:
    """How the episodes in scenes with several objects end, one row per file of `SCENE_FILES` that exists."""
    files = [(tests / d / "clutter_failures_train.json", label) for d, label in SCENE_FILES]
    return {"head": ["Version, start", *SCENE_HEAD],
            "rows": [scene_row(label, json.loads(f.read_text())[0]) for f, label in files if f.is_file()]}


def video_sections(store: Path, out: Path) -> list[dict]:
    """One `video/<M>` section per `milestones/<version>_<M>M.mp4`, newest first; writes the page copies to `out`."""
    clips = {int(re.search(r"_(\d+)M$", v.stem)[1]): v for v in (store / "milestones").glob(f"{store.name}_*M.mp4")}
    for v in clips.values():
        page_video(v, out / v.name)
    return [{"id": f"video/{m}", "heading": f"Video at {m} M steps", "video": clips[m].name}
            for m in sorted(clips, reverse=True)]


def build_v36b(store: Path, ref_store: Path) -> None:
    """Figures, video and story.json of v36b from `store` (= runs/reports/v36b), compared with v29 in `ref_store`."""
    from tacfind.report.versions import read_run
    rows, ref, v35 = read_run(store)["rows"], read_run(ref_store)["rows"], read_run(store.parent / "v35")
    tests, out = store / "tests", store / "story"
    out.mkdir(parents=True, exist_ok=True)
    points = [end_point("v36b", rows), end_point("v29", ref)]
    if v35:
        last = v35["rows"][-1]["step"]
        end = cell(mean_before(v35["rows"], MEASURES[0][0], last), 100)
        remark = f" (at its end, {last / 1e6:.0f} M: {end} from search starts)" if last > V35_STEP else ""
        points.insert(1, end_point("v35", v35["rows"], V35_STEP, remark))
    panels = tuple((k, title + " (only v36b logs it)" * (i >= ONLY_RUN), *rest)
                   for i, (k, title, *rest) in enumerate(MEASURES))
    collector_figure(rows, ref, ("v36b", "v29"), out / "curves.webp", panels, "upper left")
    sections = [{"id": "result", "heading": "Result: the training rollouts at the end", "table": rollout_table(points)},
                {"id": "curves", "heading": "v36b against v29 over training", "figure": "curves.webp"}]
    if len((table := grip_table(tests))["head"]) > 1:
        sections.append({"id": "test", "heading": "The same grip test for both", "table": table})
    counts = {k: object_counts(tests, k) for k in ("near", "search", "v29_near", "v29_search")}
    if all(counts.values()):
        objects_figure(counts, out / "objects.webp")
        sections.append({"id": "objects", "heading": "The 30 training objects, 10 attempts each",
                         "figure": "objects.webp", "table": totals_table(counts)})
    if (table := scenes(tests))["rows"]:
        sections.append({"id": "scenes", "heading": "Scenes with several objects", "table": table})
    if (clip := store / "milestones" / "v36b_1000M.mp4").is_file():
        frames_figure([(clip, t, label) for t, label in FRAMES], out / "frames.webp", box=CLIP_VIEWS, views=VIEWS)
        sections.append({"id": "frames", "heading": "What the hand does (four cameras)", "figure": "frames.webp"})
    sections += [*video_sections(store, out), {"id": "poses", "heading": "Hand poses"},
                 {"id": "next", "heading": "What comes next"}]
    (out / "story.json").write_text(json.dumps({"sections": sections}, indent=1))


def build_v36a(store: Path, ref_store: Path) -> None:
    """Figures, videos and story.json of v36a from `store` (= runs/reports/v36a): its start, v29 in `ref_store`, in the
    table, and v36b (next to `store`) in the curves. Can be rebuilt while the run trains."""
    from tacfind.report.versions import read_run
    run, ref, scratch = read_run(store), read_run(ref_store)["rows"], read_run(store.parent / "v36b")
    rows, out = run["rows"], store / "story"
    now, planned = rows[-1]["step"] / 1e6, run["cfg"]["train"]["stages"]["collector"]["iters"] * rows[0]["step"] / 1e6
    out.mkdir(parents=True, exist_ok=True)
    heading = (f"Interim result: still training, {now:.0f} M of {planned:.0f} M env steps" if now < planned else
               "Result: the training rollouts at the end")
    sections = [{"id": "result", "heading": heading, "table": rollout_table(
        [end_point("v36a", rows), end_point("v29", ref, remark=" (v36a's starting point)")])}]
    if scratch:
        collector_figure(rows, scratch["rows"], ("v36a", "v36b"), out / "curves.webp", MEASURES, "upper left")
        sections.append({"id": "curves", "heading": "v36a (from v29's weights) against v36b (from random weights)",
                         "figure": "curves.webp"})
    sections += [*video_sections(store, out), {"id": "next", "heading": "What comes next"}]
    (out / "story.json").write_text(json.dumps({"sections": sections}, indent=1))
