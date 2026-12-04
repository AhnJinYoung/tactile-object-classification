"""Tables of a target-finding evaluation for the report's Evaluation block (`tacfind/report/evaluation.py`).

Input: the eval_<split>.json files written by `scripts/evaluate.py --find-eval` (`tacfind/train/find_eval.py`), one per
object split, and optionally those of a version to compare with (`compare_with` in runs.yaml). Output: generic tables
{"title", "caption", "head", "rows": [{"head", "cells"}]} with every number formatted, so the page only lays them out.
"""

SPLITS = {"train": "training objects", "heldout": "held-out objects"}
ACTIONS = {"mean": "mean action", "sampled": "sampled actions"}


def pct(r: dict | None) -> str:
    """"62.0 % (2,541)" of a rate record {"k", "n", "rate", "ci"}."""
    return "n/a" if not r or r.get("rate") is None else f"{100 * r['rate']:.1f} % ({r['k']:,})"


def num(v, d: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{d}f}"


def half_width(rates: list[dict]) -> float:
    """Largest half-width of the 95 % intervals, percentage points."""
    return max((50 * (r["ci"][1] - r["ci"][0]) for r in rates if r and r.get("ci")), default=0.0)


def table(title: str, caption: str, head: list[str], rows: list[tuple[str, list[str]]]) -> dict:
    return {"title": title, "caption": caption, "head": head, "rows": [{"head": h, "cells": c} for h, c in rows]}


def conditions(ev: dict, action: str, scene: str):
    """(row label, condition tables) of every split evaluated with `action` in `scene` (present | absent)."""
    for split, e in ev.items():
        c = e["conditions"].get(f"{scene}_{action}")
        if c:
            yield f"{SPLITS[split]}, {ACTIONS[action]} ({c['episodes']:,} episodes)", c


def outcome_tables(ev: dict) -> list[dict]:
    rows_p, rows_a, rates = [], [], []
    for action in ACTIONS:
        for label, c in conditions(ev, action, "present"):
            o = c["outcomes"]
            rates += [o[k] for k in ("correct_pick", "wrong_pick", "no_pick", "other")]
            rows_p.append((label, [pct(o["correct_pick"]), pct(o["wrong_pick"]), pct(o["no_pick"]), pct(o["other"]),
                                   f"{pct(o['pick_precision'])}, chance {num(o['chance_precision'])}"]))
        for label, c in conditions(ev, action, "absent"):
            o = c["outcomes"]
            rates += [o[k] for k in ("no_pick", "false_pick", "other")]
            rows_a.append((label, [pct(o["no_pick"]), pct(o["false_pick"]), pct(o["other"])]))
    w = half_width(rates)
    return [table("Outcomes, target on the table", "Share of episodes (count). Correct pick = the target clamped, "
                  "lifted 10 cm and held 2 s under the shake; wrong pick = another object held the same way; no pick = "
                  "the 20 s limit; other = wedge or force failures. Pick precision = correct / all picks. 95 % "
                  f"intervals within ±{w:.1f} pp.",
                  ["correct pick", "wrong pick", "no pick", "other failure", "pick precision"], rows_p),
            table("Outcomes, target NOT on the table", "Share of episodes (count). The target encoder is given an "
                  "object of the same split that is not on the table (3-8 other objects are). No pick = correct "
                  "rejection (the 20 s limit); false pick = any object held to the end; other = wedge or force "
                  f"failures. 95 % intervals within ±{w:.1f} pp.", ["no pick (correct)", "false pick", "other failure"],
                  rows_a)]


def confusion_cells(c: dict, extra: list[str] = ()) -> list[str]:
    return [*extra, f"{c['tp']:,}", f"{c['fp']:,}", f"{c['fn']:,}", f"{c['tn']:,}", num(c["precision"]),
            num(c["recall"]), num(c["f1"]), num(c["accuracy"])]


CONF_HEAD = ["TP", "FP", "FN", "TN", "precision", "recall", "F1", "accuracy"]


def detection_tables(ev: dict, defs: dict) -> list[dict]:
    det, dec = [], []
    for action in ACTIONS:
        for split, e in ev.items():
            if action not in e:
                continue
            d, label = e[action]["detection"], f"{SPLITS[split]}, {ACTIONS[action]}"
            det.append((f"{label} ({d['episodes_each']:,} + {d['episodes_each']:,})", confusion_cells(d) + [
                f"{d['fn_wrong_pick']:,} / {d['fn_no_pick']:,} / {d['fn_other']:,}"]))
            for scene in ("present", "absent"):
                c = e["conditions"][f"{scene}_{action}"]["decisions"]
                if action == "mean":
                    dec.append((f"{label}, target {'on' if scene == 'present' else 'NOT on'} the table",
                                confusion_cells(c, [f"{c['unresolved']:,}"])))
            c = e[action]["decisions"]
            dec.append((f"{label}, both scene types", confusion_cells(c, [f"{c['unresolved']:,}"])))
    return [table("Episode-level detection: is the target on the table?", defs["detection"],
                  CONF_HEAD + ["FN: wrong pick / no pick / other"], det),
            table("Decision-level confusion: every carry is an accept / reject decision", defs["decisions"],
                  ["unresolved"] + CONF_HEAD, dec)]


def threshold_table(ev: dict, defs: dict) -> dict:
    rows = []
    for split, e in ev.items():
        if "mean" not in e or not e["mean"].get("threshold"):
            continue
        t, label = e["mean"]["threshold"], SPLITS[split]
        rows.append((f"{label}: the actor", confusion_cells(e["mean"]["decisions"], ["-", "-"])))
        for key, when in (("conf0", "at the lift"), ("conf1", "1 s into the carry")):
            for kind in ("best", "fixed"):
                c = t[key][kind]
                rows.append((f"{label}: confidence {when} >= {c['threshold']:.2f}"
                             f"{' (best F1)' if kind == 'best' else ''}",
                             confusion_cells(c, [num(t[key]["auroc"]), f"{c['threshold']:.2f}"])))
    return table("Confidence threshold rule versus the actor (carries, mean action)", defs["threshold"]
                 + " AUROC: the confidence separating target carries from other carries (0.5 = chance).",
                 ["AUROC", "threshold"] + CONF_HEAD, rows)


def search_table(ev: dict) -> dict:
    rows = []
    for scene in ("present", "absent"):
        for label, c in conditions(ev, "mean", scene):
            s, n = c["search"], c["search"]["no_pick"]
            share = " / ".join(num(v) for v in n["contact_share_per_5s"]) if n["contact_share_per_5s"] else "n/a"
            rows.append((f"target {'on' if scene == 'present' else 'NOT on'} the table, {label}",
                         [num(s["touched"], 1), num(s["lifted"], 1), num(s["time_to_pick_median"], 1),
                          pct(s.get("target_never_touched")) if scene == "present" else "-",
                          f"{n['n']:,}", num(n["last_contact_median"], 1), pct(n["contact_last_5s"]), share]))
    return table("Search behaviour (mean action)", "Per episode: distinct objects touched and lifted; median time to "
                 "a pick (s); share of target-present episodes in which the target was never touched. Episodes without "
                 "a pick (20 s): median time of the last contact (s), share with a contact in the last 5 s, and the "
                 "share of steps in contact in each 5 s of the episode (does the hand keep searching?).",
                 ["objects touched", "objects lifted", "time to pick (s)", "target never touched", "no-pick episodes",
                  "last contact (s)", "contact in the last 5 s", "contact share per 5 s (0-5 / 5-10 / 10-15 / 15-20)"],
                 rows)


def absent_tables(ev: dict, defs: dict) -> list[dict]:
    rows, pairs = [], []
    for action in ACTIONS:
        for label, c in conditions(ev, action, "absent"):
            a = c["absent"]
            if a["false_picks"]:
                rows.append((label, [f"{a['false_picks']:,}", *(
                    f"{pct(a[f'most_similar_{k}'])}, chance {num(a[f'most_similar_{k}']['chance'])}"
                    for k in ("shape", "touch", "confidence")), num(a["conf_at_pick"]["median"])]))
    for split, e in ev.items():
        a = (e["conditions"].get("absent_mean") or {}).get("absent") or {}
        pairs += [(SPLITS[split], [p["absent"].replace("_", " "), p["picked"].replace("_", " "), f"{p['count']:,}",
                                   f"{100 * p['share']:.1f} %"]) for p in a.get("top_pairs", [])[:6]]
    return [table("Target NOT on the table: is the false pick the most similar object?", defs["absent"],
                  ["false picks", "most similar by shape", "most similar by touch", "most similar by confidence",
                   "confidence at the pick (median)"], rows),
            table("Most common false picks (absent target -> picked object, mean action)", "Count and share of the "
                  "false picks of that split.", ["absent target", "picked object", "count", "share"], pairs)]


def object_table(ev: dict) -> dict:
    rows = []
    for split, e in ev.items():
        objs = [o for o in (e["conditions"].get("present_mean") or {}).get("objects", []) if o["n"] >= 20]
        for kind, part in (("best", objs[:4]), ("worst", objs[-4:][::-1])):
            rows += [(f"{SPLITS[split]}, {kind}", [o["object"].replace("_", " "), f"{o['k']}/{o['n']}",
                                                     num(o["rate"])]) for o in part]
    return table("Success per target object (target on the table, mean action)", "The four best and worst targets "
                 "of each split with at least 20 episodes as the target.", ["object", "successes / episodes",
                                                                             "success"], rows)
