"""Tables of a target-finding evaluation for the report's Evaluation block (`tacfind/report/evaluation.py`).

Input: the eval_<split>.json files written by `scripts/evaluate.py --find-eval` (`tacfind/train/find_eval.py`), one per
object split, and optionally those of a version to compare with (`compare_with` in runs.yaml). Output: a headline table
of the key numbers and collapsed detail sections of lean tables {"title", "caption", "head", "rows": [{"head",
"cells"}]}. A cell is a formatted string or {"v": value, "b": key number (bold), "sub": small muted text, "title":
tooltip with the counts}, so the page only lays them out.
"""

SPLITS = {"train": "training objects", "heldout": "zero-shot objects"}
SHORT = {"train": "training", "heldout": "zero-shot"}
CONF_HEAD = ["TP", "FP", "FN", "TN", "P", "R", "F1", "Acc"]


def num(v, d: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{d}f}"


def cell(v: str, key: bool = False, sub: str | None = None, title: str | None = None) -> dict:
    """One table cell: value, bold when a key number of our version, muted `sub`, tooltip `title`."""
    return {k: x for k, x in (("v", v), ("b", key), ("sub", sub), ("title", title)) if x}


def rate(r: dict | None, key: bool = False, sub: str | None = None) -> dict | str:
    """Cell of a rate record {"k", "n", "rate", "ci"}: the rate, with the count and 95 % interval as tooltip."""
    if not r or r.get("rate") is None:
        return "n/a"
    ci = f"; 95 % CI {r['ci'][0]:.2f}-{r['ci'][1]:.2f}" if r.get("ci") else ""
    return cell(num(r["rate"]), key, sub, f"{r['k']:,} of {r['n']:,}{ci}")


def table(title: str, caption: str, head: list[str], rows: list[tuple[str, list]]) -> dict:
    return {"title": title, "caption": caption, "head": head, "rows": [{"head": h, "cells": c} for h, c in rows]}


def section(title: str, tables: list[dict], note: str = "") -> dict:
    return {"title": title, "note": note, "tables": [t for t in tables if t["rows"]]}


def outcomes(e: dict, cond: str) -> dict:
    return (e["conditions"].get(cond) or {}).get("outcomes") or {}


def target_objects(e: dict) -> list[dict]:
    """Per-object success records of a split, target on the table, mean action."""
    return (e["conditions"].get("present_mean") or {}).get("objects", [])


def key_numbers(e: dict) -> list[tuple[float | None, str]]:
    """(value, tooltip) of the headline columns of one split, mean action."""
    p, a, d = outcomes(e, "present_mean"), outcomes(e, "absent_mean"), e["mean"]["detection"]
    rec = lambda r: (r["rate"], rate(r)["title"]) if r else (None, "")  # noqa: E731
    conf = f"per episode: TP {d['tp']:,}, FP {d['fp']:,}, FN {d['fn']:,}, TN {d['tn']:,}"
    return [rec(p.get("correct_pick")), rec(p.get("pick_precision")), rec(a.get("no_pick")),
            (d["f1"], conf), (d["accuracy"], conf)]


def headline(ev: dict, peer: tuple[str, dict] | None) -> dict:
    """Key numbers per split (ours bold), with the control version's value small next to them."""
    name, pev = peer or (None, {})
    rows = []
    for split, e in ev.items():
        theirs = key_numbers(pev[split]) if split in pev else None
        rows.append((SPLITS[split], [cell(num(v), True, f"vs {num(theirs[i][0])}" if theirs else None, t)
                                     for i, (v, t) in enumerate(key_numbers(e))]))
    vs = f" Smaller number: {name}." if name else ""
    return table("", "Mean action. Success = target picked; Precision = target / picks; Rejection = no pick, target "
                 f"absent; F1, Acc per episode.{vs}", ["Success", "Precision", "Rejection", "F1", "Acc"], rows)


def outcome_section(ev: dict) -> dict:
    rows, sampled = [], []
    for scene in ("present", "absent"):
        for split, e in ev.items():
            o = outcomes(e, f"{scene}_mean")
            if not o:
                continue
            cells = [rate(o["correct_pick"], True), rate(o["wrong_pick"]), rate(o["no_pick"]), rate(o["other"]),
                     rate(o["pick_precision"], True, f"chance {num(o['chance_precision'])}")] if scene == "present" \
                else ["-", rate(o["false_pick"]), rate(o["no_pick"], True), rate(o["other"]), "-"]
            rows.append((f"{SHORT[split]}, target {'on table' if scene == 'present' else 'absent'}", cells))
    for split, e in ev.items():
        p, a = outcomes(e, "present_sampled"), outcomes(e, "absent_sampled")
        if p and a:
            sampled.append(f"{SHORT[split]} success {num(p['correct_pick']['rate'])}, rejection "
                           f"{num(a['no_pick']['rate'])}")
    note = f"Sampled actions (as in training): {'; '.join(sampled)}." if sampled else ""
    return section("Outcomes per condition", [table("", "Share of episodes, mean action; hover for counts.",
                                                    ["Target picked", "Other picked", "No pick", "Failure",
                                                     "Precision"], rows)], note)


def confusion_cells(c: dict, fn_title: str | None = None, key: bool = True) -> list:
    """TP, FP, FN, TN, P, R, F1, Acc; P, F1 and Acc bold when `key` (our version's decision, not a baseline rule)."""
    return [f"{c['tp']:,}", f"{c['fp']:,}", cell(f"{c['fn']:,}", title=fn_title) if fn_title else f"{c['fn']:,}",
            f"{c['tn']:,}", cell(num(c["precision"]), key), num(c["recall"]), cell(num(c["f1"]), key),
            cell(num(c["accuracy"]), key)]


def confusion_sections(ev: dict) -> list[dict]:
    det, dec, sampled, cut = [], [], [], []
    for split, e in ev.items():
        d, c = e["mean"]["detection"], e["mean"]["decisions"]
        det.append((SHORT[split], confusion_cells(d, f"wrong pick {d['fn_wrong_pick']:,}, no pick "
                                                     f"{d['fn_no_pick']:,}, other {d['fn_other']:,}")))
        dec.append((SHORT[split], confusion_cells(c)))
        cut.append(f"{SHORT[split]} {c['unresolved']:,}")
        if "sampled" in e:
            sampled.append(f"{SHORT[split]} F1 {num(e['sampled']['detection']['f1'])}")
    return [section("Confusion counts: per episode", [table("", "Positive = the target is on the table; mean action.",
                                                            CONF_HEAD, det)],
                    f"Sampled actions: {'; '.join(sampled)}." if sampled else ""),
            section("Confusion counts: per lift", [table("", "Positive = the lifted object is the target; accepted "
                                                         "= held to the end.", CONF_HEAD, dec)],
                    f"Carries cut off by the episode end, left out: {'; '.join(cut)}.")]


def threshold_section(ev: dict) -> dict:
    rows = []
    for split, e in ev.items():
        t = e["mean"].get("threshold")
        if not t:
            continue
        rows.append((f"{SHORT[split]}: actor", ["-", "-", *confusion_cells(e["mean"]["decisions"])[4:]]))
        for key, when in (("conf0", "at lift"), ("conf1", "lift + 1 s")):
            for kind in ("best", "fixed"):
                c = t[key][kind]
                rows.append((f"{SHORT[split]}: {when}{' (best F1)' if kind == 'best' else ''}",
                             [num(t[key]["auroc"]), num(c["threshold"]), *confusion_cells(c, key=False)[4:]]))
    return section("Confidence threshold rule", [table("", "Carries accepted when the confidence >= threshold, "
                                                       "versus the actor.", ["AUROC", "Thr", *CONF_HEAD[4:]], rows)])


def absent_section(ev: dict) -> dict:
    rows, pairs = [], []
    name = lambda s: s.replace("_", " ")  # noqa: E731
    for split, e in ev.items():
        a = (e["conditions"].get("absent_mean") or {}).get("absent") or {}
        if a.get("false_picks"):
            rows.append((SHORT[split], [f"{a['false_picks']:,}", *(
                rate(a[f"most_similar_{k}"], True, f"chance {num(a[f'most_similar_{k}']['chance'])}")
                for k in ("shape", "touch", "confidence")), num(a["conf_at_pick"]["median"])]))
        pairs += [(f"{SHORT[split]}: {name(p['absent'])} → {name(p['picked'])}",
                   [f"{p['count']:,}", num(p["share"])]) for p in a.get("top_pairs", [])[:6]]
    return section("When the target is absent", [
        table("", "Share of false picks that are the most similar scene object.",
              ["False picks", "By shape", "By touch", "By confidence", "Conf. at pick"], rows),
        table("Most common false picks", "Absent target → picked object.", ["Count", "Share"], pairs)])


def search_section(ev: dict) -> dict:
    rows = []
    for scene in ("present", "absent"):
        for split, e in ev.items():
            c = e["conditions"].get(f"{scene}_mean")
            if not c:
                continue
            s, n = c["search"], c["search"]["no_pick"]
            share = " / ".join(num(v) for v in n["contact_share_per_5s"] or [])
            last5 = rate(n["contact_last_5s"])
            if isinstance(last5, dict) and share:
                last5["title"] += f"; contact share per 5 s: {share}"
            rows.append((f"{SHORT[split]}, target {'on table' if scene == 'present' else 'absent'}",
                         [num(s["touched"], 1), num(s["lifted"], 1), num(s["time_to_pick_median"], 1),
                          rate(s.get("target_never_touched")) if scene == "present" else "-", f"{n['n']:,}",
                          num(n["last_contact_median"], 1), last5]))
    return section("Search behaviour", [table("", "Means per episode, medians of times (s); last three columns: "
                                              "episodes without a pick.", ["Touched", "Lifted", "t pick (s)",
                                                                           "Target untouched", "No-pick", "Last "
                                                                           "contact (s)", "Contact last 5 s"], rows)])


def object_section(ev: dict) -> dict:
    tables = []
    for split, e in ev.items():
        objs = [o for o in target_objects(e) if o["n"] >= 20]
        rows = [(o["object"].replace("_", " "), [kind, cell(num(o["rate"]), True, f"{o['k']}/{o['n']}")])
                for kind, part in (("best", objs[:4]), ("worst", objs[-4:][::-1])) for o in part]
        tables.append(table(SPLITS[split], "Targets with at least 20 episodes.", ["", "Success"], rows))
    return section("Per object", tables)


def compare_section(version: str, ev: dict, peer: str, peer_ev: dict) -> dict:
    """Side by side of the mean-action numbers of this version (bold) and `peer`."""
    cols = [(v, s, e[s]) for s in SPLITS for v, e in ((version, ev), (peer, peer_ev)) if s in e]
    o = lambda cond, key: lambda e: (outcomes(e, cond).get(key) or {}).get("rate")  # noqa: E731
    get = {"success": o("present_mean", "correct_pick"),
           "other picked, target on table": o("present_mean", "wrong_pick"),
           "no pick, target on table": o("present_mean", "no_pick"), "precision": o("present_mean", "pick_precision"),
           "rejection": o("absent_mean", "no_pick"), "false pick, target absent": o("absent_mean", "false_pick"),
           "F1 per episode": lambda e: e["mean"]["detection"]["f1"],
           "F1 per lift": lambda e: e["mean"]["decisions"]["f1"],
           "success, sampled actions": o("present_sampled", "correct_pick")}
    rows = [(label, [cell(num(f(e)), v == version) for v, _, e in cols]) for label, f in get.items()]
    lists = lambda e: {s: {o["object"] for o in target_objects(e[s])} for s in e}  # noqa: E731
    same = "Same seeds, scenes and episode counts" if lists(ev) == lists(peer_ev) else \
        "Same episode counts, but different object lists and so different scenes"
    return section(f"Versus {peer}", [table("", f"{same}; mean action unless stated.",
                                            [f"{v}, {SHORT[s]}" for v, s, _ in cols], rows)])


def find_sections(version: str, ev: dict, peer: tuple[str, dict] | None) -> list[dict]:
    """Collapsed detail sections of a find evaluation, in reading order."""
    out = [outcome_section(ev), *confusion_sections(ev), threshold_section(ev), absent_section(ev),
           search_section(ev), object_section(ev)]
    if peer:
        out.append(compare_section(version, ev, *peer))
    return [s for s in out if s["tables"]]
