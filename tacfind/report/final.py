"""Final evaluation of a run: the few numbers that stand at the top of its report, right under the first video.

Input: the fetched files of `runs/reports/<version>/`, the best source a run has, in this order: grasp tests (search and
near starts on the training objects, scenes with several objects), the target-finding evaluation (`eval/`), the showcase
(`showcase/`), the recognition log of a perception run, and else the success rate in training. Output: page data
{"heading", "note", "table": {"head", "rows"}} for `docs/report/src/reports.js`.
"""

import json
from pathlib import Path

from tacfind.report.perception_figs import is_perception, last_mean, perception_summary

SPLITS = (("train", "Training objects"), ("heldout", "Zero-shot objects"))
STARTS = (("search", "search start"), ("near", "near start"))
# Tests kept in other places than `<version>/tests_<M>M/`: folder, prefix and suffix of the file folders, million steps.
OLD_TESTS = {"v29": ("v36b/tests", "v29_", "", 1000), "v36b": ("v36b/tests", "", "", 1000),
             "v35": ("v35/milestones/629M", "", "629", 629)}
TEST_NOTE = ("Tests without action noise. Search start: the hand starts away from the objects. Near start: it starts "
             "at the object. One object: 30 training objects, 10 attempts each; several objects: 64 episodes.")
NOTES = {"v29": " v29 is scored by v36b's stricter grip rule, which it was not trained with.",
         "v36b": " v36b's fingers could pass through each other, so its numbers are too good.",
         "v38": " The G1 (v38) searches a smaller area than the UR10e (v39)."}


def share(k: int, n: int) -> str:
    return f"{100 * k / n:.0f} % ({k:,} of {n:,})" if n else "n/a"


def load(path: Path) -> dict | list:
    return json.loads(path.read_text())


def test_files(store: Path, version: str) -> tuple[int, dict[str, list[Path]]] | None:
    """(million env steps, {"search" | "near" | "fail_search" | "fail_near": result files}) of the last grasp test."""
    folder, pre, post, steps = OLD_TESTS.get(version, ("", "", "", 0))
    folder = store / folder
    if not steps:
        done = {int(p.name[len("tests_"):-1]): p for p in (store / version).glob("tests_*M") if p.is_dir()}
        if not done:
            return None
        steps = max(done)
        folder = done[steps]
    files = {s: sorted(folder.glob(f"{pre}{s}{post}_[0-2]/results_train.json")) for s, _ in STARTS}
    fails = {f"fail_{s}": folder / f"{pre}fail_{s}{post}" / "clutter_failures_train.json" for s, _ in STARTS}
    if version == "v29":  # one failure file, from search starts
        fails = {"fail_search": folder / "v29_fail" / "clutter_failures_train.json"}
    files |= {k: [f] for k, f in fails.items() if f.is_file()}
    return (steps, files) if files["search"] else None


def test_cells(files: dict[str, list[Path]]) -> list[str]:
    """Success rates: one object from both starts, then several objects from both starts ("not tested" if missing)."""
    cells = []
    for s, _ in STARTS:
        objects = [o for f in files.get(s, []) for o in load(f)["objects"]]
        cells.append(share(sum(o["successes"] for o in objects), sum(o["attempts"] for o in objects)))
    for s, _ in STARTS:
        ends = [load(f)[0] for f in files.get(f"fail_{s}", [])]
        cells.append(share(ends[0]["episodes"] - ends[0]["failures"], ends[0]["episodes"]) if ends else "not tested")
    return cells


def grasp_table(store: Path, version: str, peer: str | None) -> dict | None:
    """Success rates in the grasp tests, beside those of the version it is compared with."""
    tested = [(v, test_files(store, v)) for v in (version, peer) if v]
    if tested[0][1] is None:
        return None
    tested = [(v, t) for v, t in tested if t]
    rows = [f"Success rate, {many}{start}" for many in ("", "several objects, ") for _, start in STARTS]
    columns = [test_cells(files) for _, (_, files) in tested]
    return {"head": ["", *[f"{v}, {steps} M steps" for v, (steps, _) in tested]],
            "rows": [[label, *cells] for label, *cells in zip(rows, *columns)]}


def find_table(folder: Path) -> dict | None:
    """Target-finding evaluation: picks of the target, wrong picks, and the pick decisions scored as a classifier."""
    ev = [(label, folder / f"eval_{s}.json") for s, label in SPLITS]
    ev = [(label, load(f)["conditions"]["present_mean"]) for label, f in ev if f.is_file()]
    if not ev:
        return None
    rate = lambda c, k: share(c["outcomes"][k]["k"], c["outcomes"][k]["n"])  # noqa: E731
    rows = [["Success rate (target picked)", *(rate(c, "correct_pick") for _, c in ev)],
            ["Wrong object picked", *(rate(c, "wrong_pick") for _, c in ev)],
            ["F1", *(f"{c['decisions']['f1']:.2f}" for _, c in ev)],
            ["Accuracy", *(f"{c['decisions']['accuracy']:.2f}" for _, c in ev)]]
    return {"head": ["", *[label for label, _ in ev]], "rows": rows}


def showcase_table(folder: Path) -> dict | None:
    """Success rate of the showcase attempts, per object split."""
    shown = [(label, load(f)["objects"]) for s, label in SPLITS if (f := folder / f"results_{s}.json").is_file()]
    if not shown:
        return None
    total = lambda objects, k: sum(o[k] for o in objects)  # noqa: E731
    return {"head": ["", *[label for label, _ in shown]],
            "rows": [["Success rate", *(share(total(o, "successes"), total(o, "attempts")) for _, o in shown)]]}


def recognition_table(rows: list[dict]) -> dict:
    """Recognition numbers of a perception run: training objects and zero-shot objects."""
    p, f = perception_summary(rows), lambda v: "n/a" if v is None else f"{v:.2f}"
    return {"head": ["", *[label for _, label in SPLITS]],
            "rows": [["Target recognition, AUROC (chance 0.50)", f(p["auroc"]), f(p["aurocHeld"])],
                     ["Top-1 accuracy among the objects in the scene", f(p["scene"]), f(p["sceneHeld"])]]}


def final_data(store: Path, version: str, rows: list[dict], peer: str | None = None, running: bool = False
               ) -> dict | None:
    """The block of `version` (None when the run logged no success rate either).

    Args:
        store: folder of the fetched runs. rows: its metrics. peer: the version it is compared with.
        running: the run still trains, so its numbers are not final.
    """
    heading = "Latest evaluation" if running else "Final evaluation"
    if table := grasp_table(store, version, peer):
        return {"heading": heading, "note": TEST_NOTE + "".join(NOTES.get(v, "") for v in (version, peer)),
                "table": table}
    if table := find_table(store / version / "eval"):
        return {"heading": heading, "note": "The target is on the table, among other objects.", "table": table}
    if table := showcase_table(store / version / "showcase"):
        return {"heading": heading, "note": "One object on the table, 20 attempts per object, no action noise.",
                "table": table}
    if is_perception(rows):
        return {"heading": heading, "note": "From the training log; zero-shot: the last probe.",
                "table": recognition_table(rows)}
    rates = [("Success rate in training", last_mean(rows, "rollout/success_rate", 20)),
             ("Success rate in training, search start", last_mean(rows, "rollout/success_search", 20))]
    cells = [[label, f"{100 * v:.0f} %"] for label, v in rates if v is not None]
    return {"heading": heading, "note": "This run had no separate test: last 20 logged iterations of the training.",
            "table": {"head": ["", version], "rows": cells}} if cells else None
