"""Confusable-objects block of a version's report (Reports tab, under the failure cases), from the confusability and
operating-point analysis (`tacfind/diagnostics/confuse_report.py`) copied into the report store:
runs/reports/<version>/confusability/ (confusability.json and the PNG figures; published as WebP).

Every number is read from confusability.json and formatted here; the interpretation bullets are
`confuse/<version>/<n>` of docs/report/notes.yaml; the page script is docs/report/src/confuse.js.
"""

import json
from pathlib import Path

from PIL import Image

from tacfind.report.failure_block import notes

SPLITS = {"train": "training objects", "heldout": "zero-shot objects"}
TOP = ("operating_point", "confidence_distributions")
DETAIL = ("scene_rules", "error_split", "error_vs_distance", "matrices_train", "matrices_heldout")
CAPTIONS = {
    "operating_point": "Offline pick gate: F1, success and accuracy if a hold counted as a pick only when the "
                       "confidence is at least tau (solid: at the pick; dashed: max over the hold; dotted: optimistic "
                       "counterfactual); dots: the closed-loop gate runs.",
    "confidence_distributions": "Confidence of the holds by what was held and what happened (ECDFs), and the "
                                "reliability of the max confidence over a carry.",
    "scene_rules": "Pick rules that know the clouds of the other objects on the table (the frozen matcher run with "
                   "each as the target): accept only if the target ranks first (scene argmax), or by the margin to "
                   "the best other object; catalogue = every object of the split as candidate. Offline, re-deciding "
                   "the picks of one 1024 + 1024-episode run (52-92 episodes per condition have a look-alike); a "
                   "rejected pick counts as no pick.",
    "error_split": "Wrong and false picks by class: (i) same felt shape, (ii) separable by shape and by the touch "
                   "features but picked, (iii) the touch features already confuse the pair; and the sensitivity of "
                   "the class-(ii) share to the thresholds.",
    "error_vs_distance": "Error rate of every (target, other object) pair against its distances.",
    "matrices_train": "Training objects: felt-shape distance, shape-code cosine, touch-probe confusion and confidence, "
                      "one object order.",
    "matrices_heldout": "Zero-shot objects: the same four matrices."}
f2, pct = (lambda x: f"{x:.2f}"), (lambda x: f"{100 * x:.0f} %")


def headline(r: dict) -> list[str]:
    """The measured headline sentences, one per finding (both splits where both exist)."""
    out = []
    for s, name in SPLITS.items():
        x, g = r[s], r[s]["gate"]
        e = x["errors"]
        tot = {c: e["present"][c] + e["absent"][c] for c in ("i", "ii", "iii")}
        n = max(sum(tot.values()), 1)
        sw = g["sweeps"]["conf_end"]["pessimistic"]["points"]
        out.append(f"{name.capitalize()}: of {sum(tot.values()):.0f} wrong and false picks, {pct(tot['i'] / n)} are "
                   f"between objects of the same felt shape (< {r['settings']['delta_mm']:g} mm), {pct(tot['ii'] / n)} "
                   f"between objects the touch features separate, {pct(tot['iii'] / n)} the touch features confuse.")
        th = x["touch"]["heads"]
        out.append(f"{name.capitalize()}: per 1.5 s touch window, a linear probe names the object with top-1 "
                   f"{f2(max(th['z_touch_linear']['top1'], th['e_touch_linear']['top1']))}; the nearest shape code "
                   f"{f2(th['code']['top1'])} (chance {f2(x['touch']['chance'])}).")
        out.append(f"{name.capitalize()}: a confidence gate at the pick changes F1 from {f2(sw['max_success']['f1'])} "
                   f"(no gate) to at most {f2(sw['max_f1']['f1'])} (tau {sw['max_f1']['tau']:g}); success "
                   f"{f2(sw['max_success']['success'])} -> {f2(sw['max_f1']['success'])}.")
        loop = g.get("closed_loop", {}).get("taus", {})
        if loop:
            out.append(f"{name.capitalize()}, closed loop (frozen v15, hold restarts below tau): F1 "
                       + ", ".join(f"{f2(v['pooled']['f1'])} at tau {t}" for t, v in loop.items())
                       + "; success " + ", ".join(f2(v["present"]["correct_pick"]["rate"]) for v in loop.values())
                       + ".")
        if "scene" in g:
            sc = g["scene"]  # its own episodes: the baseline is the same run without a gate
            a, p0 = sc["scene_argmax"]["all"]["at_half"], sc["conf_end"]["all"]["pessimistic"]["max_success"]
            p0 = p0["pick_precision"]
            out.append(f"{name.capitalize()}: accepting a pick only when the target ranks first among the scene "
                       f"objects (matcher run on every cloud) moves pick precision {f2(p0)}"
                       f" -> {f2(a['pessimistic']['pick_precision'])}, accuracy -> {f2(a['pessimistic']['accuracy'])}, "
                       f"F1 -> {f2(a['pessimistic']['f1'])} (rejected pick = no pick) or {f2(a['optimistic']['f1'])} "
                       f"(search continues), success -> {f2(a['pessimistic']['success'])}.")
    return out


def tables(r: dict) -> dict:
    """Top confusable pairs (both splits) and the closed-loop gate runs, as header + formatted rows."""
    pairs = [[SPLITS[s], p["target"], p["picked"], str(p["errors"]), pct(p["rate"]), f"{p['felt_aligned']:.1f}",
              f"{p['d_extent_mid']:.1f}", f2(p["latent_cos"]), f2(p["probe_confuse"]), f2(p["conf_mean_grasp"])]
             for s in SPLITS for p in r[s]["top_pairs"][:6]]
    loop = []
    for s in SPLITS:
        for tau, row in r[s]["gate"].get("closed_loop", {}).get("taus", {}).items():
            d = row["pooled"]
            loop.append([SPLITS[s], tau, f2(d["recall"]), f2(d["precision"]), f2(d["f1"]), f2(d["accuracy"]),
                         pct(row["absent"]["no_pick"]["rate"])])
    head = ["split", "target", "picked", "errors", "rate", "felt shape (mm)", "middle extent gap (mm)",
            "shape-code cosine", "touch-probe confusion", "confidence"]
    return {"pairs": {"head": head, "rows": pairs},
            "loop": {"head": ["split", "tau", "success", "precision", "F1", "accuracy", "rejection (absent)"],
                     "rows": loop}}


def confuse_data(store: Path, version: str) -> tuple[dict, dict[str, Path]] | None:
    """(Block, {published path: file}) of a version, or None without confusability.json in its store."""
    folder, published = store / version / "confusability", f"reports/{version}/confusability"
    path = folder / "confusability.json"
    if not path.is_file():
        return None
    r = json.loads(path.read_text())
    files, figs = {}, {}
    for key in TOP + DETAIL:
        png, webp = folder / f"{key}.png", folder / f"{key}.webp"
        if png.is_file():
            if not webp.is_file() or webp.stat().st_mtime < png.stat().st_mtime:
                Image.open(png).save(webp, quality=88)
            figs[key] = {"src": f"{published}/{key}.webp", "caption": CAPTIONS[key]}
            files[figs[key]["src"]] = webp
    return {"headline": headline(r), "notes": notes(version, block="confuse"), "tables": tables(r),
            "top": [figs[k] for k in TOP if k in figs], "detail": [figs[k] for k in DETAIL if k in figs],
            "settings": r["settings"]}, files
