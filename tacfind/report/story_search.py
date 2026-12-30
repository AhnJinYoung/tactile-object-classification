"""Story block of the matchers that learn to search from random weights (`tacfind.report.story`): v37 against v36b, v39
against v37, v38 (the same design on the G1) against v39; it finds all fetched milestones by itself. Laptop side, CPU
(matplotlib, ffmpeg).
Input: `runs/reports/<version>/metrics.jsonl` of both and, for the version itself, `milestones/<version>_<M>M.mp4` and
`tests_<M>M/` (near_* / search_*: evaluation json, fail_near / fail_search: failure json) of the checkpoint at M million
env steps; the diagnosis figures add theirs (`story_diag.py`). Output: story.json, figures and page videos in
`runs/reports/<version>/story/`; captions are the `story/<version>/*` comments of docs/report/notes.yaml.
"""

import json
from collections.abc import Callable
from pathlib import Path

from tacfind.report.story import last_mean, pct
from tacfind.report.story_diag import collapse_figure, contact_table, near, objects_figure, responses, touch_figure
from tacfind.report.story_free import object_counts, video_sections
from tacfind.report.story_grip import SCENE_HEAD, scene_row
from tacfind.report.story_ycb import collector_figure

PANELS = (("rollout/success_search", "success from search starts", 100, "% of episodes"),
          ("rollout/success_pregrasp", "success starting near an object", 100, "% of episodes"),
          ("rollout/first_touch_within_5s_search", "search: touch within 5 s", 100, "% of episodes"),
          ("rollout/left_end_rate", "ended by leaving the table", 100, "% of episodes"),
          ("rollout/pose_odd_frac", "odd hand pose", 100, "% of steps"))
COLUMNS = (("rollout/success_pregrasp", "Success rate, near start"),
           ("rollout/success_search", "Success rate, search start"),
           ("rollout/first_touch_within_5s_search", "Search: touch within 5 s"),
           ("rollout/idle_frac", "Hand high, touching nothing"), ("rollout/pose_odd_frac", "Odd hand pose"),
           ("rollout/left_end_rate", "Episodes ended by leaving"))
STARTS = (("search", "search start"), ("near", "near start"))


def milestone_tests(store: Path) -> dict[int, Path]:
    """{million env steps: folder} of the fetched `tests_<M>M` folders, ascending."""
    return dict(sorted((int(p.name[len("tests_"):-1]), p) for p in store.glob("tests_*M") if p.is_dir()))


def result_table(run: list[dict], ref: list[dict], names: tuple[str, str], step: float,
                 continued: bool = False) -> dict:
    """`COLUMNS` of run and reference at the same env step, or at the newest one of a version that is not there yet
    (mean of the last 10 logs). A run `continued` from trained weights is held against the end of the reference."""
    show = lambda v: "not logged" if v != v else pct(v)  # noqa: E731
    return {"head": ["Version, env steps", *[label for _, label in COLUMNS]],
            "rows": [[f"{n}, {min(at, rows[-1]['step']) / 1e6:.0f} M",
                      *[show(last_mean(rows, k, at)) for k, _ in COLUMNS]]
                     for n, rows, at in zip(names, (run, ref), (step, ref[-1]["step"] if continued else step))]}


def checkpoint_step(m: int, per_iter: int, every: int = 96) -> int:
    """Env steps of the numbered checkpoint at `m` million (one is saved every `every` iterations of `per_iter` env
    steps), else `m` million. Logs after it can belong to a restart, whose first iterations are not representative."""
    step = round(m * 1e6 / per_iter / every) * every * per_iter
    return step if round(step / 1e6) == m else m * 10**6


def checkpoint_table(tests: dict[int, Path]) -> dict:
    """Successes over all training objects per milestone, one object on the table, from both kinds of start, and the
    attempts in which the hand pushes the object off the table."""
    total = lambda t, s: "{} of {}".format(*map(sum, zip(*object_counts(t, s).values())))  # noqa: E731
    objects = lambda t, s: (o for f in t.glob(f"{s}_[12]/results_train.json")  # noqa: E731
                            for o in json.loads(f.read_text())["objects"])
    fallen = lambda t, s: str(sum(o.get("pushed_off_attempts", 0) for o in objects(t, s)))  # noqa: E731
    return {"head": ["Env steps", "Success, near start", "Success, search start",
                     "Pushed off the table, near", "Pushed off the table, search"],
            "rows": [[f"{m} M", *(count(t, s) for count in (total, fallen) for s in ("near", "search"))]
                     for m, t in tests.items()]}


def scene_table(tests: dict[int, Path]) -> dict:
    """How the episodes in scenes with several objects end, per start and milestone (counts)."""
    counts = lambda t, s: json.loads((t / f"fail_{s}" / "clutter_failures_train.json").read_text())[0]  # noqa: E731
    return {"head": ["Env steps, start", *SCENE_HEAD],
            "rows": [scene_row(f"{m} M, {label}", counts(t, start))
                     for start, label in STARTS for m, t in tests.items()]}


def final_table(tests: dict[int, Path], ref: dict[int, Path], names: tuple[str, str]) -> dict:
    """Success rates of the last checkpoint in the tests (no action noise), beside the reference's last one: one object
    on the table (30 training objects, 10 attempts each) and scenes with several objects."""
    share = lambda n, total: f"{100 * n / total:.0f} % ({n} of {total})"  # noqa: E731
    last = [(f"{n}, {max(t)} M", t[max(t)]) for n, t in zip(names, (tests, ref)) if t]
    rows = [[f"Success rate, {label}", *(share(*map(sum, zip(*object_counts(t, s).values()))) for _, t in last)]
            for s, label in STARTS]
    for s, label in STARTS:
        ends = [json.loads((t / f"fail_{s}" / "clutter_failures_train.json").read_text())[0] for _, t in last]
        rows.append([f"Success rate, several objects, {label}",
                     *(share(c["episodes"] - c["failures"], c["episodes"]) for c in ends)])
    return {"head": ["Final evaluation", *[label for label, _ in last]], "rows": rows}


def versus(table: Callable[[dict[int, Path]], dict], tests: dict[int, Path], ref: dict[int, Path],
           names: tuple[str, str], continued: bool = False) -> dict:
    """`table` of the run's milestones and, where the reference has the same ones, its rows below, named by version.
    A run `continued` from trained weights gets the reference's last milestone instead."""
    out, same = table(tests), {m: t for m, t in ref.items() if (m == max(ref) if continued else near(m, tests))}
    if same:
        out["rows"] = [[f"{n}, {label}", *cells] for n, t in zip(names, (tests, same))
                       for label, *cells in table(t)["rows"]]
    return out


def collapse_step(gone: list[dict]) -> float:
    """Million env steps of the largest value loss in `gone`: the update that broke the policy."""
    return max(gone, key=lambda r: r.get("loss/value") or 0.0)["step"] / 1e6


def stuck_step(rows: list[dict]) -> float:
    """Million env steps after which every update of the run was cut off by the safety stop."""
    return max(r["step"] for r in rows if not r.get("ppo/halted")) / 1e6


def diagnosis_sections(store: Path, out: Path, rows: list[dict], ref: list[dict], names: tuple[str, str],
                       continued: bool = False) -> list[dict]:
    """Why the search fails, as far as the measurements are fetched (`story_diag.py`); the reference's own ones serve
    unless `store` has them. A `continued` run is shown against the newest measurement of the reference."""
    sections, lost = [], store / "collapsed" / "metrics.jsonl"
    data = {k: d for k, d in (responses(store.parent / names[1]) | responses(store)).items() if k[0] in names}
    if continued:
        newest = max((m for v, m in data if v == names[1]), default=None)
        data = {k: d for k, d in data.items() if k[0] == names[0] or k[1] == newest}
    if {v for v, _ in data} == set(names):
        touch_figure(data, names, out / "touch.webp")
        sections += [{"id": "touch", "heading": "Diagnosis: what the hand does when it finds an object",
                      "figure": "touch.webp"},
                     {"id": "tell", "heading": "Diagnosis: object or table?", "table": contact_table(data)}]
    if lost.is_file():
        gone = [json.loads(line) for line in lost.read_text().splitlines()]
        at = [collapse_step(gone), stuck_step(rows)]
        collapse_figure(rows, gone, ref, names, at, out / "collapse.webp")
        sections.append({"id": "collapse", "figure": "collapse.webp",
                         "heading": f"Diagnosis: the collapses at {at[0]:.0f} M and {at[1]:.0f} M env steps"})
    return sections


def build(store: Path, ref_store: Path) -> None:
    """Curves, videos and story.json of the version in `store` (= runs/reports/<version>), compared with `ref_store`."""
    from tacfind.report.versions import read_run
    run, ref, names = read_run(store), read_run(ref_store)["rows"], (store.name, ref_store.name)
    rows, out = run["rows"], store / "story"
    tests, ref_tests = milestone_tests(store), milestone_tests(ref_store)
    planned, last = run["cfg"]["train"]["stages"]["collector"]["iters"] * rows[0]["step"] / 1e6, rows[-1]["step"] / 1e6
    continued = bool(run["cfg"].get("init_from"))
    newest, training = max(tests), run["summary"].get("status") == "running"
    state = f"still training, {planned:.0f} M planned" if training else f"stopped at {last:.0f} M of {planned:.0f} M"
    logs = {k: [n for n, log in zip(names, (rows, ref)) if any(k in r for r in log)] for k, *_ in PANELS}
    panels = [(k, title + f" (only {logs[k][0]})" * (len(logs[k]) == 1), *rest) for k, title, *rest in PANELS]
    out.mkdir(parents=True, exist_ok=True)
    collector_figure(rows, ref, names, out / "curves.webp", panels, "upper left", x_max=planned)
    objects_figure(tests, out / "objects.webp")
    videos = video_sections(store, out)  # newest first; `lead`: shown among the videos that open the page
    sections = [
        *videos[:1], {"id": "final", "heading": f"Final evaluation at {newest} M env steps", "lead": True,
                      "table": final_table(tests, ref_tests, names)}, *videos[1:],
        {"id": "result", "heading": f"Success rate in training at {newest} M env steps ({state})",
         "table": result_table(rows, ref, names, checkpoint_step(newest, rows[0]["step"]), continued)},
        *diagnosis_sections(store, out, rows, ref, names, continued),
        {"id": "curves", "heading": f"{names[0]} against {names[1]} over training", "figure": "curves.webp"},
        {"id": "objects", "heading": "Checkpoints: 30 training objects, 10 attempts each",
         "table": versus(checkpoint_table, tests, ref_tests, names, continued), "figure": "objects.webp"},
        {"id": "scenes", "heading": "Checkpoints: scenes with several objects",
         "table": versus(scene_table, tests, ref_tests, names, continued)},
        {"id": "next", "heading": "What we expect next (prediction)"}]
    (out / "story.json").write_text(json.dumps({"sections": sections}, indent=1))
