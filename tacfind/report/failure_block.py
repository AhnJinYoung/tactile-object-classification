"""Failure-cases block of a version's report (Reports tab, at the very bottom; drawn by docs/report/src/failures.js).

Sources in the version's report store `runs/reports/<version>/failures/` (git-ignored), filled by
    python -m tacfind.report.failure_block <version> <dir>
from the `failures_<split>.npz` of `scripts/evaluate.py --failures` (classified by `failures.py`) and the clips of
`tacfind/viz/failure_clips.py` (clips_<split>.json + clips/*.mp4). The interpretation bullets are the comments
`failures/<version>/<n>` of docs/report/notes.yaml. A version without a failures file shows no block.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from tacfind.report.configs import REPO
from tacfind.report.failure_stats import analyse, cards, stage_of
from tacfind.report.failures import CLASSES, SET_DOWN, load
from tacfind.report.find_tables import SPLITS, cell, table

STORE = REPO / "runs" / "reports"
NOTES = REPO / "docs" / "report" / "notes.yaml"
CAUSE = {"A": "search ended without the hand ever touching the target", "B": "touched, but no lift followed",
         "C": "carried, then released (false rejection) or still carried at the time limit",
         "D": "a distractor held to the end", "E": "a wedge grasp ended the episode",
         "F": "an object picked although the target is not on the table"}
STAGES = ("Target on table", "Target touched", "Target lifted", "Target kept")


def import_failures(src: Path, version: str, store: Path = STORE) -> Path:
    """Copy failures_*.npz, clips_*.json and clips/*.mp4 into the version's store (replacing what was there)."""
    dest = store / version / "failures"
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "clips").mkdir(parents=True)
    for f in [*src.glob("failures_*.npz"), *src.glob("clips_*.json")]:
        shutil.copy2(f, dest / f.name)
    for f in (src / "clips").glob("*.mp4"):
        shutil.copy2(f, dest / "clips" / f.name)
    return dest


def f2(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def share(k: int, n: int) -> str:
    return f"{k / n:.2f}" if n else "-"


def funnel(a: dict, split: str) -> dict:
    stage, cls, n = stage_of(a), a["cls"], len(a["cls"])
    stages = [{"label": lab, "k": int((stage >= i).sum()), "share": float((stage >= i).mean())}
              for i, lab in enumerate(STAGES)]
    drops = [[]] + [[{"cls": c, "name": CLASSES[c], "k": int(((stage == i - 1) & (cls == c)).sum()),
                      "share": float(((stage == i - 1) & (cls == c)).mean())} for c in "ABCDE"
                     if ((stage == i - 1) & (cls == c)).any()] for i in range(1, 4)]
    return {"split": SPLITS[split], "n": n, "stages": stages, "drops": drops}


def by_bins(a: dict, key: str, edges: list[float], labels: list[str], title: str, x_label: str) -> dict:
    x, cls = a["d"][key], a["cls"]
    b = np.digitize(x, edges[1:-1])
    n = [int((b == i).sum()) for i in range(len(labels))]
    return {"title": title, "x_label": x_label, "labels": labels, "n": n,
            "series": [{"cls": c, "values": [float(((b == i) & (cls == c)).sum() / max(n[i], 1))
                                             for i in range(len(labels))]} for c in "ABCDE"]}


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.0f} %" if n else "-"


def numbers(c: str, s: dict) -> tuple[list[dict], list[str], str]:
    """(Key numbers, facts, one-sentence description) of class `c` from its per-split statistics `s`."""
    tr, ho = s["train"], s["heldout"]
    both = lambda f: f"{f(tr)} / {f(ho)}"  # noqa: E731
    head = {"v": both(lambda x: share(x["k"], x["n"])), "label": "of the episodes (training / zero-shot)",
            "title": both(lambda x: f"{x['k']:,} of {x['n']:,}")}
    if c == "A":
        return [head, {"v": both(lambda x: pct(x["k"] - x["nothing"], x["k"])), "label": "touched only other objects"},
                {"v": both(lambda x: f"{100 * x['radius']:.1f}"), "label": "cm target radius (median; successes "
                 + both(lambda x: f"{100 * x['radius_ok']:.1f}") + ")"}], [
            "Contact in the last 5 s (still searching): " + both(lambda x: pct(x["searching"], x["k"])),
            "Target centre from the middle of the object zone (median): " + both(lambda x: f"{100 * x['off']:.0f} cm")
            + "; successes " + both(lambda x: f"{100 * x['off_ok']:.0f} cm"),
            "Closest tcp approach to the target's bounding sphere (median): "
            + both(lambda x: f"{100 * x['approach']:.0f} cm")], (
            "The time ran out while the hand searched among the other objects; it never touched the target.")
    if c == "B":
        return [head, {"v": both(lambda x: f2(x["conf"])), "label": "highest confidence while touching the target "
                       "(median; successes " + both(lambda x: f2(x["conf_ok"])) + ")"},
                {"v": both(lambda x: f"{x['on_s']:.1f} s"), "label": "pads on the target in all (median; successes "
                 + both(lambda x: f"{x['on_ok']:.1f} s") + ")"}], [], (
            "The hand touched the target but never lifted it before the time ran out.")
    if c == "C":
        return [head, {"v": both(lambda x: f2(x["conf"])), "label": "highest confidence in a released target carry "
                       "(median; kept carries " + both(lambda x: f2(x["conf_ok"])) + ")"},
                {"v": both(lambda x: pct(x["set_down"], x["released"])), "label": "of those releases set the "
                 f"target down (< {100 * SET_DOWN:.0f} cm above the table); the rest let it fall"}], [
            "Released target carries: " + both(lambda x: f"{x['released']:,}") + "; median carry "
            + both(lambda x: f"{x['carry_s']:.1f} s"),
            "Episodes still carrying the target at the time limit: " + both(lambda x: f"{x['cut']}")], (
            "The target was lifted and then released, or found so late that it was still being carried when the "
            "time ran out; nothing was picked.")
    if c == "D":
        return [head, {"v": both(lambda x: f2(x["conf"])), "label": "confidence at the end (median; successes "
                       + both(lambda x: f2(x["conf_ok"])) + ")"},
                {"v": both(lambda x: pct(x["rank1"], x["k"])), "label": "picked the distractor most similar in shape "
                 "to the target (chance " + both(lambda x: pct(x["chance"] or 0, 1)) + ")"}], [
            "Before the wrong pick, the target was never touched / touched only / lifted and released: training "
            + " / ".join(map(str, tr["stage"])) + "; zero-shot " + " / ".join(map(str, ho["stage"])),
            "Most common pairs (target -> picked), training: " + "; ".join(tr["pairs"]),
            "Zero-shot: " + "; ".join(ho["pairs"])], "Another object was held to the end: a wrong pick."
    if c == "E":
        return [head], [], "A wedge grasp (carried without a pad clamp for too long) ended the episode."
    return [head, {"v": both(lambda x: f2(x["conf"])), "label": "confidence at the false pick (median)"},
            {"v": both(lambda x: pct(x["rank1"], x["k"])), "label": "picked the scene object most similar in shape "
             "to the absent target (chance " + both(lambda x: pct(x["chance"] or 0, 1)) + ")"}], [
        "Most common pairs (absent target -> picked), training: " + "; ".join(tr["pairs"]),
        "Zero-shot: " + "; ".join(ho["pairs"])], (
        "The target was not on the table, and the robot picked an object anyway.")


CHART = {"A": ("Target bounding radius", "cm", 2),
         "B": ("Highest confidence while touching the target", "confidence", 1),
         "C": ("Highest confidence during a target carry", "confidence", 1),
         "D": ("Confidence at the end of the episode", "confidence", 1),
         "F": ("Confidence at the end of the episode", "confidence", 1)}


def chart(c: str, h: dict) -> dict | None:
    """Grouped-bar chart spec of a class's histogram `h` (training objects): the class against the successes."""
    if c not in CHART or not h:
        return None
    title, x_label, d = CHART[c]
    e = h["edges"]
    return {"title": f"{title} (training objects)", "x_label": x_label,
            "labels": [f"{e[i]:.{d}g}" for i in range(len(e) - 1)],
            "groups": [{"name": g["name"], "cls": c if i == 0 else None, "share": g["share"], "n": g["n"],
                        "median": f2(g["median"])} for i, g in enumerate(h["groups"])]}


def clip_entries(clips: list[dict], version: str, published: str) -> dict[str, list[dict]]:
    """{class: player entries} of the failure clips: settings badges (the Evaluation block's tones) and facts."""
    name = lambda s: (s or "-").replace("_", " ")  # noqa: E731
    out = {}
    for c in clips:
        absent = c["condition"] == "absent"
        out.setdefault(c["class"], []).append({
            "src": f"{published}/{c['file']}", "label": f"{c['class']}, {name(c['target'])}",
            "badges": [{"k": "Version", "v": f"{version} {c.get('actor', '')}".strip(), "tone": "version"},
                       {"k": "Objects", "v": "training" if c["split"] == "train" else "zero-shot", "tone": c["split"]},
                       {"k": "Target", "v": f"{'NOT on the table' if absent else 'on the table'}: {name(c['target'])}",
                        "tone": "absent" if absent else "present"},
                       {"k": "Class", "v": f"{c['class']} {CLASSES[c['class']].lower()}", "tone": "bad"},
                       {"k": "Outcome", "v": c.get("outcome_text", "-"), "tone": "warn" if c["outcome"] == 2 else
                        "bad"}],
            "facts": [["Objects in scene", ", ".join(map(name, c["objects"]))],
                      ["Touched", ", ".join(map(name, c.get("objects_touched", []))) or "-"],
                      ["Lifted", ", ".join(map(name, c.get("objects_lifted", []))) or "-"],
                      ["Picked", name(c["picked"]) if c["outcome"] == 1 else "-"], ["Length", f"{c['t_end']:.1f} s"],
                      ["Confidence at end", f"{c['conf_end']:.2f}"]],
            "why": c["why"] + ("" if c.get("reproduced", True) else " (replay differed from the record)")})
    return out


def check(an: dict, evals: dict) -> list[str]:
    """Splits whose outcome counts differ from the published evaluation (eval_<split>.json), empty when all match."""
    bad = []
    for split, a in an.items():
        if split not in evals:
            bad.append(f"{split}: no published evaluation")
            continue
        for cond, keys in (("present", ("correct_pick", "wrong_pick", "no_pick", "other")),
                           ("absent", (None, "false_pick", "no_pick", "other"))):
            pub = evals[split]["conditions"][f"{cond}_mean"]["outcomes"]
            got = np.bincount(a[cond]["ep"]["outcome"], minlength=4)
            if any(k and pub[k]["k"] != int(got[i]) for i, k in enumerate(keys)):
                bad.append(f"{split} {cond}")
    return bad


def notes(version: str, path: Path = NOTES, block: str = "failures") -> list[str]:
    """The interpretation bullets `<block>/<version>/<n>` of notes.yaml, in order."""
    import yaml
    raw = yaml.safe_load(path.read_text()) or {} if path.is_file() else {}
    keys = sorted((k for k in raw if str(k).startswith(f"{block}/{version}/")), key=lambda k: int(k.split("/")[-1]))
    return [str(raw[k]) for k in keys]


def block(an: dict, evals: dict, clips: list[dict], version: str, published: str) -> dict:
    """The page block (see docs/report/src/failures.js) of a version's analysed splits `an`."""
    st = cards(an)
    order = sorted("ABCDE", key=lambda c: -st[c]["train"]["k"]) + ["F"]
    e0 = next(iter(evals.values()), {})
    bad, n = check(an, evals), len(an["train"]["present"]["cls"])
    rows = []
    for c in order:
        tr, ho = st[c]["train"], st[c]["heldout"]
        rows.append({"head": f"{c} {CLASSES[c]}", "cells": [
            cell(share(tr["k"], tr["n"]), True, f"{tr['k']:,}", f"{tr['k']:,} of {tr['n']:,} episodes"),
            cell(share(ho["k"], ho["n"]), True, f"{ho['k']:,}", f"{ho['k']:,} of {ho['n']:,} episodes"),
            cell(share(tr["k"], tr["fail"]), False, None, f"{tr['k']:,} of {tr['fail']:,} failures"), CAUSE[c]]})
    cls_clips = clip_entries(clips, version, published)
    scene = []
    for s in ("train", "heldout"):
        p = an[s]["present"]
        scene += [by_bins(p, "n_obj", [0, 2.5, 3.5, 4.5, 5.5, 9], ["2", "3", "4", "5", "6-8"],
                          f"By objects in the scene, {SPLITS[s]}", "objects in the scene"),
                  by_bins(p, "radius", [0, 0.04, 0.06, 0.08, 0.12, 1], ["<4", "4-6", "6-8", "8-12", ">12"],
                          f"By target size, {SPLITS[s]}", "target bounding radius, cm")]
    return {"note": f"{e0.get('label', version)}, mean action, seed {e0.get('seed', 0)}: every episode of the "
                    f"evaluation ({n:,} with the target on the table and {n:,} without it, per object split) has "
                    "exactly one class, by where it broke down. Totals "
                    + ("match the published evaluation table." if not bad else f"DIFFER from the published "
                                                                              f"evaluation: {', '.join(bad)}."),
            "funnel": [funnel(an[s]["present"], s) for s in ("train", "heldout")],
            "table": table("Failure classes", "Share of the episodes of their scene type (count small); share of all "
                           "failures of that type on training objects. A-E: target on the table; F: target absent.",
                           ["Training", "Zero-shot", "Of failures", "Cause"], [(r["head"], r["cells"]) for r in rows]),
            "scene_title": "Failure share by scene size and target size (target on the table)", "scene": scene,
            "legend": [{"cls": c, "name": CLASSES[c]} for c in "ABCDE"],
            "classes": [card_data(c, st[c], cls_clips.get(c, [])) for c in order if st[c]["train"]["k"] +
                        st[c]["heldout"]["k"]],
            "suggests": notes(version), "definitions": DEFINITIONS}


def card_data(c: str, s: dict, clips: list[dict]) -> dict:
    nums, facts, sentence = numbers(c, s)
    return {"id": c, "name": CLASSES[c], "sentence": sentence, "numbers": nums, "facts": facts,
            "chart": chart(c, s["train"].get("chart")), "clips": clips,
            "objects_title": "Most affected targets (rate of this class; hover for counts)" if c != "F" else
            "Most affected absent targets (false-pick rate; hover for counts)",
            "objects": [{"split": SPLITS[sp], "rows": [{"object": r["object"].replace("_", " "), "k": r["k"],
                                                        "n": r["n"], "rate": share(r["k"], r["n"])}
                                                       for r in s[sp]["objects"]]} for sp in ("train", "heldout")]}


DEFINITIONS = [
    ["Objects", "Zero-shot objects: objects never seen in training; only their shape (point cloud) is given."],
    ["Classes", "Target on the table: A no pick and the target never touched; B no pick, the target touched but never "
                "lifted; C no pick, the target lifted (carried off the table) at least once; D another object held "
                "to the end (wrong pick, whatever happened to the target before); E a wedge, physics or force "
                "failure ended the episode. Target absent: F an object held to the end (false pick)."],
    ["Funnel", "Furthest stage the target reached: touched (a pad on it), lifted (a carry began), kept (held to the "
               "end: success). The segments right of a bar are the episodes lost at that stage, by class."],
    ["Statistics", "Target radius: the bounding radius of its point cloud. Distance from the middle: horizontal "
                   "distance of the target's centre from the mean start position of all objects of the split. Closest "
                   "approach: smallest tcp-to-centre distance minus the bounding radius. Confidence: the matcher's "
                   "confidence the actor acted on, highest while a pad touched the target, during a carry, or at the "
                   "episode end. Set down: the released target's lowest point within 3 cm of the table. Shape "
                   "similarity: cosine of the shape codes z_target, ranked among the scene's other objects."],
    ["Clips", "Two per class, one per object split: the episode closest to the class median of (the card's statistic, "
              "objects touched, episode length), each in units of its interquartile range, among each world's first "
              "four episodes (class C: among those that released the target); replayed with the evaluation's seed and "
              "checked against the record (outcome, target, length)."]]


def failures_data(store: Path, version: str) -> tuple[dict, dict[str, Path]] | None:
    """(Failure-cases block, {published path: file}) of a version, or None when its store holds no failures file."""
    folder, published = store / version / "failures", f"reports/{version}/failures"
    recs = {s: folder / f"failures_{s}.npz" for s in ("train", "heldout")}
    if not all(p.is_file() for p in recs.values()):
        return None
    an = {s: analyse(load(p)) for s, p in recs.items()}
    evals = {s: json.loads(p.read_text()) for s in recs if (p := store / version / "eval" / f"eval_{s}.json").is_file()}
    clips = [c for s in recs if (p := folder / f"clips_{s}.json").is_file() for c in json.loads(p.read_text())]
    clips = [c for c in clips if (folder / c["file"]).is_file()]
    return block(an, evals, clips, version, published), {f"{published}/{c['file']}": folder / c["file"] for c in clips}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version")
    ap.add_argument("src", type=Path, help="directory with failures_<split>.npz, clips_<split>.json, clips/")
    args = ap.parse_args()
    print(f"imported into {import_failures(args.src, args.version)}")
