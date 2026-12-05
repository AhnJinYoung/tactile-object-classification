"""Evaluation block of a version's report (Reports tab), right under the version's summary: a headline table of the key
numbers (ours bold, the `compare_with` control small next to them), detail sections collapsed by default, the
definitions collapsed at the end, then the evaluation clips.

Sources in the version's report store `runs/reports/<version>/eval/` (git-ignored), filled by
    python -m tacfind.report.evaluation <version> <evaluation dir>
- eval_<split>.json and clips/*.mp4 of `scripts/evaluate.py --find-eval` (target finding, `tacfind/train/find_eval.py`):
  turned into tables by `find_tables.py`, compared with the version named `compare_with` in runs.yaml;
- any other *.json holding ready tables {"title", "intro": [...], "tables": [{"title", "caption", "head", "rows"}]}:
  a later evaluation only drops such a file there; it becomes one detail section (open when there is no headline).
Perception versions (frozen actor, `perception_figs`) show their final recognition numbers from the training log.
"""

import argparse
import json
import shutil
from pathlib import Path

from tacfind.report.configs import REPO
from tacfind.report.find_tables import SHORT, SPLITS, cell, find_sections, headline, num, section, table

STORE = REPO / "runs" / "reports"
OUTCOMES = {1: ("false pick", "bad"), 2: ("correct rejection", "good"), 3: ("failure", "bad")}  # target absent
PRESENT = {0: ("success", "good"), 1: ("wrong pick", "bad"), 2: ("timeout", "warn"), 3: ("failure", "bad")}


def import_eval(src: Path, version: str, store: Path = STORE) -> Path:
    """Copy an evaluation directory's *.json and clips/*.mp4 into the version's store (replacing what was there)."""
    dest = store / version / "eval"
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "clips").mkdir(parents=True)
    for f in src.glob("*.json"):
        shutil.copy2(f, dest / f.name)
    for f in (src / "clips").glob("*.mp4"):
        shutil.copy2(f, dest / "clips" / f.name)
    return dest


def load_find(folder: Path) -> dict:
    """{split: eval json} of the find evaluation in `folder` (training objects first)."""
    files = {p.stem.removeprefix("eval_"): json.loads(p.read_text()) for p in folder.glob("eval_*.json")}
    return {s: files[s] for s in SPLITS if s in files}


def clip_entry(c: dict, version: str, label: str, published: str) -> dict:
    """Player entry of one evaluation clip: a short tile label, setting badges {k, v, tone} (tone: good | bad | warn |
    a neutral kind; the text always names the state) and plain facts [name, value], all from the clip's metadata."""
    absent = c["condition"] == "absent"
    what, tone = (OUTCOMES if absent else PRESENT).get(c["outcome"], ("?", ""))
    name = lambda s: (s or "-").replace("_", " ")  # noqa: E731
    run = " ".join(w for w in label.split()[0].split("_") if w not in (version, "find"))  # "v15_find_perception last"
    facts = [["Picked", name(c.get("picked")) if c.get("picked") and c["outcome"] <= 1 else "-"],
             ["Objects in scene", ", ".join(map(name, c["objects"]))], ["Touched", str(c["touched"])],
             ["Length", f"{c['t_end']:.1f} s"]]
    if c.get("conf_end") is not None:
        facts.append(["Confidence at end", f"{c['conf_end']:.2f}"])
    return {"src": f"{published}/{c['file']}", "label": f"{version}, {SHORT[c['split']]}, "
                                                        f"{'target absent' if absent else 'target on table'}",
            "badges": [{"k": "Version", "v": f"{version} {run}".strip(), "tone": "version"},
                       {"k": "Objects", "v": SHORT[c["split"]], "tone": c["split"]},
                       {"k": "Target", "v": f"{'NOT on the table' if absent else 'on the table'}: {name(c['target'])}",
                        "tone": "absent" if absent else "present"},
                       {"k": "Outcome", "v": what, "tone": tone}],
            "facts": facts, "title": f"Chosen as {c['why']}."}


def find_definitions(ev: dict) -> list[list[str]]:
    """(term, definition) pairs of a find evaluation, shown collapsed at the end of the block."""
    e0 = next(iter(ev.values()))
    n, defs = e0["episodes_per_world"], e0["definitions"]
    physics = f" Physics: {e0['physics']}." if e0.get("physics") else ""
    return [["Setup", f"Frozen weights ({e0['label']}), {e0['worlds']} worlds per split, seed {e0['seed']}; every "
                      f"world plays {n['mean']} episodes with the mean action and {n['sampled']} with sampled actions "
                      f"(as in training), with the target on the table and, in the same scenes, without it.{physics}"],
            ["Objects", "Training objects: the objects of the training worlds. Zero-shot objects: objects never "
                        "seen in training; only their shape (point cloud) is given."],
            ["Outcomes", "Target picked = the target clamped, lifted 10 cm and held 2 s under the shake; other picked "
                         "= another object held so; no pick = the 20 s limit; failure = wedge or force failure. "
                         "Precision = target picks / all picks; rejection = no pick when the target encoder is given "
                         "an object of the split that is not on the table."],
            ["Per episode", defs["detection"]], ["Per lift", defs["decisions"]],
            ["Threshold rule", defs["threshold"] + " AUROC: the confidence separating target carries from others."],
            ["Target absent", defs["absent"]],
            ["Search", "Distinct objects touched and lifted per episode; median time to a pick; share of "
                       "target-present episodes in which the target was never touched. Episodes without a pick: median "
                       "time of the last contact, share with a contact in the last 5 s (tooltip: share of steps in "
                       "contact per 5 s)."],
            ["Numbers", "Rates are shares in [0, 1]; hover a number for its count and 95 % interval. P = precision, "
                        "R = recall, Acc = accuracy, Thr = threshold."]]


def find_block(version: str, ev: dict, published: str, peer: tuple[str, dict] | None) -> dict:
    e0 = next(iter(ev.values()))
    n = (e0["conditions"].get("present_mean") or {}).get("episodes", 0)
    return {"headline": headline(ev, peer), "note": f"{e0['label']}; {n:,} episodes with the target and as many "
                                                    "without, per split.",
            "sections": find_sections(version, ev, peer), "definitions": find_definitions(ev),
            "clips": [clip_entry(c, version, e["label"], published) for e in ev.values() for c in e.get("clips", [])]}


def perception_block(p: dict) -> dict:
    """Final recognition numbers of a perception version (training log): headline and library top-1."""
    keys = (("train", ("scene", "library", "auroc")), ("heldout", ("sceneHeld", "libraryHeld", "aurocHeld")))
    head = table("", "Top-1: the touched object named among the scene's objects; AUROC: confidence, target versus "
                 "distractor touches.", ["Scene top-1", "AUROC"],
                 [(SPLITS[s], [cell(num(p[a]), True, f"chance {num(p['chance'])}"), cell(num(p[c]), True)])
                  for s, (a, _, c) in keys])
    lib = table("", "Among all objects of the split.", ["Library top-1"],
                [(f"{SPLITS[s]} ({p.get('nTrain' if s == 'train' else 'nHeld') or 'n/a'})", [num(p[b])])
                 for s, (_, b, _) in keys])
    return {"headline": head, "note": "From the training log.", "sections": [section("Library top-1", [lib])],
            "clips": [], "definitions": [
                ["Objects", "Zero-shot objects: objects never seen in training; only their shape (point cloud) "
                            "is given."],
                ["Source", "Training objects: mean of the last 10 logs; zero-shot objects: the last probe."],
                ["Top-1", "The touched object named correctly among the scene's objects or the split's library."],
                ["AUROC", "Of the confidence separating touches on the target from touches on distractors "
                          "(0.5 = chance)."]]}


def eval_data(store: Path, version: str, peer: str | None = None, perception: dict | None = None
              ) -> tuple[dict, dict[str, Path]] | None:
    """(Evaluation block data, {published path: file}) of a version, or None when it has no evaluation."""
    folder, published = store / version / "eval", f"reports/{version}/eval"
    ev = load_find(folder) if folder.is_dir() else {}
    peer_ev = load_find(store / peer / "eval") if peer and (store / peer / "eval").is_dir() else {}
    block = find_block(version, ev, published, (peer, peer_ev) if peer_ev else None) if ev else \
        perception_block(perception) if perception else \
        {"headline": None, "note": "", "sections": [], "definitions": [], "clips": []}
    for f in sorted(folder.glob("*.json")) if folder.is_dir() else []:  # ready-made tables of other evaluations
        extra = json.loads(f.read_text())
        if "tables" in extra:
            block["sections"].append({**section(extra.get("title") or extra["tables"][0]["title"], extra["tables"],
                                                " ".join(extra.get("intro", []))), "open": not block["headline"]})
    if not block["headline"] and not block["sections"]:
        return None
    files = {c["src"]: folder / c["src"].removeprefix(f"{published}/") for c in block["clips"]}
    files = {k: v for k, v in files.items() if v.is_file()}
    block["clips"] = [c for c in block["clips"] if c["src"] in files]
    return block, files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version")
    ap.add_argument("src", type=Path, help="evaluation directory (eval_*.json, clips/)")
    args = ap.parse_args()
    print(f"imported into {import_eval(args.src, args.version)}")
