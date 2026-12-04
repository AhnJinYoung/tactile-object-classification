"""Evaluation block of a version's report (Reports tab), right under the version's summary: whatever evaluation tables
the version has, each with its one-line definition, then its evaluation clips.

Sources in the version's report store `runs/reports/<version>/eval/` (git-ignored), filled by
    python -m tacfind.report.evaluation <version> <evaluation dir>
- eval_<split>.json and clips/*.mp4 of `scripts/evaluate.py --find-eval` (target finding, `tacfind/train/find_eval.py`):
  turned into tables by `find_tables.py`, plus a side-by-side with the version named `compare_with` in runs.yaml;
- any other *.json holding ready tables {"intro": [...], "tables": [{"title", "caption", "head", "rows"}]}: a later
  evaluation only drops such a file there.
Perception versions (frozen actor, `perception_figs`) show their final recognition numbers from the training log.
"""

import argparse
import json
import shutil
from pathlib import Path

from tacfind.report.configs import REPO
from tacfind.report.find_tables import (SPLITS, absent_tables, detection_tables, num, object_table, outcome_tables,
                                        pct, search_table, table, threshold_table)

STORE = REPO / "runs" / "reports"
OUTCOMES = {0: "target picked", 1: "false pick", 2: "no pick", 3: "failure"}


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


def summary_lines(version: str, ev: dict) -> list[str]:
    """Measured headline sentences of a find evaluation (mean action)."""
    out = []
    for split, e in ev.items():
        p, a = e["conditions"].get("present_mean"), e["conditions"].get("absent_mean")
        if not p or not a:
            continue
        ab, s = a["absent"], a["search"]["no_pick"]
        line = (f"{version}, {SPLITS[split]}, mean action ({p['episodes']:,} + {a['episodes']:,} episodes): with the "
                f"target on the table it picks the target in {pct(p['outcomes']['correct_pick'])} and another object "
                f"in {pct(p['outcomes']['wrong_pick'])}; without it, it picks nothing in "
                f"{pct(a['outcomes']['no_pick'])} and some object in {pct(a['outcomes']['false_pick'])}.")
        if ab["false_picks"]:
            sh = ab["most_similar_shape"]
            line += (f" A false pick is the scene object most similar in shape to the absent target in {pct(sh)} "
                     f"(chance {num(sh['chance'])}); the confidence at the pick is {num(ab['conf_at_pick']['median'])} "
                     f"(median).")
        if s["n"]:
            line += (f" Without a pick the hand is still in contact in the last 5 s in {pct(s['contact_last_5s'])} "
                     f"(last contact at {num(s['last_contact_median'], 1)} s, median).")
        out.append(line)
    return out


def compare_table(version: str, ev: dict, peer: str, peer_ev: dict) -> dict:
    """Side-by-side of the key mean-action numbers of this version and `peer`."""
    cols = [(v, s, e[s]) for s in SPLITS for v, e in ((version, ev), (peer, peer_ev)) if s in e]
    o = lambda e, cond, key: pct(((e["conditions"].get(cond) or {}).get("outcomes") or {}).get(key))  # noqa: E731
    f1 = lambda c: f"{num(c['f1'])} / {num(c['accuracy'])}"  # noqa: E731
    get = {  # row label -> value of one evaluation split
        "correct pick (target on the table)": lambda e: o(e, "present_mean", "correct_pick"),
        "wrong pick (target on the table)": lambda e: o(e, "present_mean", "wrong_pick"),
        "no pick (target on the table)": lambda e: o(e, "present_mean", "no_pick"),
        "pick precision (target on the table)": lambda e: o(e, "present_mean", "pick_precision"),
        "false pick (target NOT on the table)": lambda e: o(e, "absent_mean", "false_pick"),
        "no pick (target NOT on the table)": lambda e: o(e, "absent_mean", "no_pick"),
        "episode-level F1 / accuracy": lambda e: f1(e["mean"]["detection"]),
        "decision-level F1 / accuracy": lambda e: f1(e["mean"]["decisions"]),
        "correct pick, sampled actions": lambda e: o(e, "present_sampled", "correct_pick"),
    }
    return table(f"{version} versus {peer} (mean action unless stated)", "Same seeds, scenes and episode counts for "
                 "both versions; definitions as in the tables above.", [f"{v}, {SPLITS[s]}" for v, s, _ in cols],
                 [(label, [f(e) for *_, e in cols]) for label, f in get.items()])


def clip_entry(c: dict, version: str, published: str) -> dict:
    """Player entry of one evaluation clip with its one-line description."""
    scene = "target NOT on the table" if c["condition"] == "absent" else "target on the table"
    what = OUTCOMES.get(c["outcome"], "?") if c["condition"] == "absent" else \
        {0: "success", 1: "wrong pick", 2: "no pick (time limit)", 3: "failure"}[c["outcome"]]
    picked = f"; picked {c['picked']}" if c.get("picked") and c["outcome"] <= 1 else ""
    name = lambda s: (s or "-").replace("_", " ")  # noqa: E731
    return {"src": f"{published}/{c['file']}", "label": f"{version}, {SPLITS[c['split']]}, {scene}: {what}",
            "caption": f"Target {name(c['target'])}{picked}; objects touched: {c['touched']}; {c['t_end']:.1f} s. "
                       f"Scene: {', '.join(map(name, c['objects']))}. Chosen as {c['why']}."}


def find_block(version: str, ev: dict, published: str, peer: tuple[str, dict] | None) -> dict:
    defs = next(iter(ev.values()))["definitions"]
    n = {s: e["episodes_per_world"] for s, e in ev.items()}
    e0 = next(iter(ev.values()))
    physics = f" Physics: {e0['physics']}." if e0.get("physics") else ""
    intro = [f"Frozen weights ({e0['label']}), {e0['worlds']} worlds per split with seed {e0['seed']}; every world "
             f"plays its first {n[next(iter(n))]['mean']} episodes with the mean action (deterministic) and its "
             f"first {n[next(iter(n))]['sampled']} with sampled actions (as in training), with the target on the table "
             "and, in the same scenes, without it. Training-time numbers are sampled-action means over the last "
             f"iterations; the sampled rows here are the comparable ones.{physics}"] + summary_lines(version, ev)
    tables = outcome_tables(ev) + detection_tables(ev, defs) + [threshold_table(ev, defs), search_table(ev)] + \
        absent_tables(ev, defs) + [object_table(ev)]
    if peer:
        tables.append(compare_table(version, ev, *peer))
    clips = [clip_entry(c, version, published) for e in ev.values() for c in e.get("clips", [])]
    return {"intro": intro, "tables": [t for t in tables if t["rows"]], "clips": clips}


def perception_block(p: dict) -> dict:
    """Final recognition numbers of a perception version (training log) as an evaluation table."""
    rows = [(f"{SPLITS[s]}", [f"{num(p[a])} (chance {num(p['chance'])})", num(p[b]), num(p[c])])
            for s, (a, b, c) in (("train", ("scene", "library", "auroc")),
                                 ("heldout", ("sceneHeld", "libraryHeld", "aurocHeld")))]
    return {"intro": [], "clips": [], "tables": [table(
        "Final recognition (from the training log)", "Training objects: mean of the last 10 logs; held-out objects: "
        "the last probe. Top-1 = the touched object named correctly among the scene's objects or the split's library "
        f"({p.get('nTrain') or 'n/a'} / {p.get('nHeld') or 'n/a'} objects); AUROC of the confidence separating touches "
        "on the target from touches on distractors (0.5 = chance).",
        ["top-1 among the scene objects", "top-1 in the library", "confidence AUROC"], rows)]}


def eval_data(store: Path, version: str, peer: str | None = None, perception: dict | None = None
              ) -> tuple[dict, dict[str, Path]] | None:
    """(Evaluation block data, {published path: file}) of a version, or None when it has no evaluation."""
    folder, published = store / version / "eval", f"reports/{version}/eval"
    ev = load_find(folder) if folder.is_dir() else {}
    peer_ev = load_find(store / peer / "eval") if peer and (store / peer / "eval").is_dir() else {}
    block = find_block(version, ev, published, (peer, peer_ev) if peer_ev else None) if ev else \
        perception_block(perception) if perception else {"intro": [], "tables": [], "clips": []}
    for f in sorted(folder.glob("*.json")) if folder.is_dir() else []:  # ready-made tables of other evaluations
        extra = json.loads(f.read_text())
        if "tables" in extra:
            block["intro"] += extra.get("intro", [])
            block["tables"] += extra["tables"]
    if not block["tables"]:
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
