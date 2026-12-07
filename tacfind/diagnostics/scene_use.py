"""Paired comparison of a find run (v18 scene set, v17 direct) with its base run (v15) on the failure records of the
same find evaluation (numpy, CPU): outcome shifts per episode on identical scenes, failure classes side by side,
keep / release against the matcher's logged confidence (read by v15, not by v17), whether a scene-set actor's
decisions follow the scene statistics it reads (p_target, margin), scenes with a look-alike, target-absent
behaviour. Writes the tables as an extra section of the version's Evaluation block (`tacfind/report/evaluation.py`
shows any `eval/*.json` with "tables") and the raw numbers for the README:

    python -m tacfind.diagnostics.scene_use <v18 failures dir> <v15 failures dir> <library.npz> <out.json> [v18 v15]

library.npz is the confusability library (`scripts/evaluate.py --confusability`): look-alike = felt shape (aligned
Chamfer of the collision hulls) closer than 4 mm, as in the confusability analysis.
"""

import json
import sys
from pathlib import Path

import numpy as np

from tacfind.diagnostics.gate_report import auroc
from tacfind.report.failures import CLASSES, classify, load
from tacfind.report.find_tables import SHORT, cell, num, table

DELTA_MM = 4.0
PRESENT = ("success", "wrong pick", "timeout", "other")  # outcome codes 0..3, target on the table
ABSENT = ("false pick", "no pick", "other")  # outcome codes 1, 2, 3, target absent


def paired(ep_a: dict, ep_b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the episodes played on identical scenes (same world, episode index, target and scene) in a and b."""
    key = {(int(w), int(e)): i for i, (w, e) in enumerate(zip(ep_b["world"], ep_b["ep"]))}
    ia, ib = [], []
    for i, (w, e) in enumerate(zip(ep_a["world"], ep_a["ep"])):
        j = key.get((int(w), int(e)))
        if j is not None and ep_a["target"][i] == ep_b["target"][j] and \
                np.array_equal(ep_a["scene"][i], ep_b["scene"][j]):
            ia.append(i)
            ib.append(j)
    return np.array(ia, int), np.array(ib, int)


def transitions(o_a: np.ndarray, o_b: np.ndarray, present: bool) -> np.ndarray:
    """(n, n) counts: row = outcome in a (the base run), column = outcome in b."""
    codes = (0, 1, 2, 3) if present else (1, 2, 3)
    return np.array([[int(((o_a == x) & (o_b == y)).sum()) for y in codes] for x in codes])


def lookalike(ep: dict, felt_mm: np.ndarray, delta: float = DELTA_MM) -> np.ndarray:
    """(episodes,) bool: an object other than the target whose felt shape is within `delta` mm of it is on the
    table (felt_mm: (L, L) aligned hull Chamfer of the library, mm)."""
    t, scene = ep["target"], ep["scene"]
    close = felt_mm[t[:, None], scene.clip(0)] < delta
    return ((scene >= 0) & (scene != t[:, None]) & close).any(1)


def scene_rates(ep: dict, mask: np.ndarray, present: bool) -> dict:
    o = ep["outcome"][mask]
    picks = int(((o == 0) | (o == 1)).sum())
    if present:
        return {"n": int(mask.sum()), "success": float((o == 0).mean()) if len(o) else None,
                "precision": float((o == 0).sum() / picks) if picks else None}
    return {"n": int(mask.sum()), "false_pick": float((o == 1).mean()) if len(o) else None}


def carry_use(rec: dict) -> dict:
    """How the scene-set actor's keep / release decisions relate to the statistics it read (last carried step)."""
    out = {}
    groups = {}
    for cond in ("present", "absent"):
        c = rec[cond]["carry"]
        if "rel_last" not in c:
            return {}
        res = ~c["unresolved"]
        groups |= {f"{cond}_{tag}": {k: v[m] for k, v in c.items()} for tag, m in (
            ("kept_target", res & c["is_target"] & c["accepted"]),
            ("released_target", res & c["is_target"] & ~c["accepted"]),
            ("kept_other", res & ~c["is_target"] & c["accepted"]),
            ("released_other", res & ~c["is_target"] & ~c["accepted"]))}
    for g, c in groups.items():
        if not len(c["accepted"]):
            continue
        p, m = c["rel_last"][:, 0], c["rel_last"][:, 1]
        out[g] = {"n": int(len(p)), "p_median": float(np.median(p)), "margin_median": float(np.median(m)),
                  "argmax": float((m > 0).mean()), "p1_median": float(np.median(c["rel1"][:, 0])),
                  "p0_median": float(np.median(c["rel0"][:, 0])), "conf_median": float(np.median(c["conf_max"]))}
    allc = {k: np.concatenate([rec[cnd]["carry"][k][~rec[cnd]["carry"]["unresolved"]] for cnd in ("present",
                                                                                                    "absent")])
            for k in ("rel_last", "rel1", "accepted", "is_target", "conf_max")}
    t, acc, m = allc["is_target"], allc["accepted"], allc["rel_last"][:, 1]
    kept = acc
    out["auroc"] = {"p_last_target_vs_other": auroc(allc["rel_last"][:, 0], t),
                    "p1_target_vs_other": auroc(allc["rel1"][:, 0], t),
                    "conf_target_vs_other": auroc(allc["conf_max"], t),
                    "margin_kept_vs_released": auroc(m, acc),
                    "margin_kept_vs_released_targets": auroc(m[t], acc[t]),
                    "margin_kept_vs_released_others": auroc(m[~t], acc[~t])}
    out["kept"] = {"n": int(kept.sum()), "not_argmax": int((kept & (m <= 0)).sum()),
                   "not_argmax_target": int((kept & t & (m <= 0)).sum()),
                   "not_argmax_other": int((kept & ~t & (m <= 0)).sum()),
                   "argmax_other": int((kept & ~t & (m > 0)).sum())}
    out["release_rate"] = {f"{who}_{side}": float((~acc[w & s]).mean()) if (w & s).any() else None
                           for who, w in (("target", t), ("other", ~t)) for side, s in (("argmax", m > 0),
                                                                                        ("not_argmax", m <= 0))}
    out["release_n"] = {f"{who}_{side}": int((w & s).sum()) for who, w in (("target", t), ("other", ~t))
                        for side, s in (("argmax", m > 0), ("not_argmax", m <= 0))}
    return out


def decision(rec: dict) -> dict:
    """Keep / release of resolved carries against the matcher's highest confidence in the carry (logged for every
    actor, read only by some), and the search behind them (target on the table)."""
    c = {k: np.concatenate([rec[cnd]["carry"][k][~rec[cnd]["carry"]["unresolved"]] for cnd in ("present", "absent")])
         for k in ("is_target", "accepted", "conf_max", "conf1")}
    t, acc, conf = c["is_target"].astype(bool), c["accepted"].astype(bool), c["conf_max"]
    ep = rec["present"]["ep"]
    med = lambda x: float(np.median(x)) if len(x) else None  # noqa: E731
    tgt = (ep["scene"] == ep["target"][:, None]) & (ep["scene"] >= 0)  # (E, K)
    touched, lifted = (ep["scene"] >= 0) & (ep["t_touch"] >= 0), ep["n_lift"] > 0  # t_touch -1: never
    first = np.where(lifted, ep["t_lift"], np.inf).argmin(1)
    return {"lift_touched_target": float(lifted[touched & tgt].mean()),
            "lift_touched_other": float(lifted[touched & ~tgt].mean()),
            "first_lift_target": float(tgt[np.arange(len(first)), first][lifted.any(1)].mean()),
            "n_other": int((~t).sum()), "n_target": int(t.sum()),
            "release_other": float((~acc[~t]).mean()) if (~t).any() else None,
            "release_target": float((~acc[t]).mean()) if t.any() else None,
            "auroc_keep_other": auroc(conf[~t], acc[~t]), "auroc_keep_target": auroc(conf[t], acc[t]),
            "auroc_keep_other_1s": auroc(c["conf1"][~t], acc[~t]), "auroc_target_vs_other": auroc(conf, t),
            "carries": float(ep["carries"].mean()), "touched": float(ep["touched"].mean()),
            "target_touched": float(ep["target_touched"].mean()),
            "t_success": med(ep["t_end"][ep["outcome"] == 0]), "t_wrong": med(ep["t_end"][ep["outcome"] == 1])}


def analyse(new: dict, base: dict, felt_mm: np.ndarray) -> dict:
    """Per split: paired transitions, class counts, look-alike scenes and the use of the scene statistics."""
    out = {}
    for split in new:
        r, s = {}, {}
        for cond in ("present", "absent"):
            en, eb = new[split][cond]["ep"], base[split][cond]["ep"]
            ia, ib = paired(eb, en)
            s[cond] = {"paired": int(len(ia)), "of": int(len(en["outcome"])),
                       "matrix": transitions(eb["outcome"][ia], en["outcome"][ib], cond == "present").tolist()}
            cn, cb = classify(en, cond == "present"), classify(eb, cond == "present")
            s[f"classes_{cond}"] = {c: [int((cb == c).sum()), int((cn == c).sum())] for c in ["ok", *CLASSES]}
            ln, lb = lookalike(en, felt_mm), lookalike(eb, felt_mm)
            s[f"lookalike_{cond}"] = {tag: [scene_rates(eb, lb == w, cond == "present"),
                                            scene_rates(en, ln == w, cond == "present")]
                                      for tag, w in (("with", True), ("without", False))}
            if "rel_end" in en and cond == "absent":
                f = en["outcome"] == 1
                r["absent_false_pick_p_median"] = float(np.median(en["rel_end"][f, 0])) if f.any() else None
                r["absent_false_pick_argmax"] = float((en["rel_end"][f, 1] > 0).mean()) if f.any() else None
        s["use"] = carry_use(new[split]) | r
        s["decision"] = [decision(base[split]), decision(new[split])]
        out[split] = s
    return out


def tables(an: dict, names: tuple[str, str]) -> list[dict]:
    """The page tables of `analyse` (names: (new version, base version))."""
    nv, bv = names
    out = []
    for split, s in an.items():
        m, p = np.array(s["present"]["matrix"]), s["present"]
        rows = [(f"{bv}: {lab}", [f"{v:,}" for v in m[i]] + [f"{m[i].sum():,}"]) for i, lab in enumerate(PRESENT)]
        rows.append((f"{nv} total", [cell(f"{v:,}", True) for v in m.sum(0)] + [f"{m.sum():,}"]))
        out.append(table(f"Outcome shifts on identical scenes, {SHORT[split]} objects, target on the table",
                         f"{p['paired']:,} of {p['of']:,} episodes played on the same scene by both runs (same world, "
                         f"episode, target and objects); row: {bv}'s outcome, column: {nv}'s.",
                         [f"{nv}: {x}" for x in PRESENT] + ["total"], rows))
        a = np.array(s["absent"]["matrix"])
        out.append(table(f"Outcome shifts on identical scenes, {SHORT[split]} objects, target absent",
                         f"{s['absent']['paired']:,} of {s['absent']['of']:,} episodes paired.",
                         [f"{nv}: {x}" for x in ABSENT] + ["total"],
                         [(f"{bv}: {lab}", [f"{v:,}" for v in a[i]] + [f"{a[i].sum():,}"])
                          for i, lab in enumerate(ABSENT)]))
    rows = []
    for split, s in an.items():
        n = sum(v[0] for v in s["classes_present"].values())
        na = sum(v[0] for v in s["classes_absent"].values())
        for c in ["ok", *CLASSES]:
            for cond, tot in (("present", n), ("absent", na)):
                b, v = s[f"classes_{cond}"].get(c, [0, 0])
                if (c == "F" and cond == "present") or (c in "ABCD" and cond == "absent") or not (b or v):
                    continue
                lab = ("success" if cond == "present" else "correct rejection") if c == "ok" else \
                    f"{c}: {CLASSES[c]}"
                rows.append((f"{SHORT[split]}, {lab}", [cell(num(v / tot), True, f"vs {num(b / tot)}",
                                                             f"{v:,} vs {b:,} of {tot:,}")]))
    out.append(table("Failure classes", f"Share of the episodes per class, {nv} (bold) vs {bv}; classes as in the "
                     "failure cases below (A-E target on the table, F target absent).", ["Share"], rows))
    rows = []
    for split, s in an.items():
        for cond, key in (("present", "precision"), ("absent", "false_pick")):
            for tag in ("with", "without"):
                b, v = s[f"lookalike_{cond}"][tag]
                vals = [cell(num(v["success"]), True, f"vs {num(b['success'])}"),
                        cell(num(v["precision"]), True, f"vs {num(b['precision'])}")] if cond == "present" else \
                    ["-", cell(num(v["false_pick"]), True, f"vs {num(b['false_pick'])}")]
                rows.append((f"{SHORT[split]}, target {'on table' if cond == 'present' else 'absent'}, {tag} "
                             f"look-alike ({v['n']:,})", vals))
    out.append(table("Scenes with a look-alike of the target", f"Look-alike: another object on the table whose felt "
                     f"shape is within {DELTA_MM:g} mm of the target's (aligned hull Chamfer, as in v15's "
                     f"confusability analysis). {nv} bold, {bv} small.", ["Success", "Precision / false pick"],
                     rows))
    out.append(decision_table(an, names))
    out += use_tables(an, nv)
    return out


def decision_table(an: dict, names: tuple[str, str]) -> dict:
    """Lift selection, keep / release against the matcher's confidence and the search, new (bold) vs base (small)."""
    nv, bv = names
    cols = {"lift_touched_target": "lift touched target", "lift_touched_other": "lift touched other",
            "first_lift_target": "first lift target", "release_other": "release other",
            "release_target": "release target", "auroc_keep_other": "AUROC keep other",
            "auroc_keep_other_1s": "AUROC keep other 1 s", "auroc_keep_target": "AUROC keep target",
            "auroc_target_vs_other": "AUROC target", "carries": "carries", "touched": "touched",
            "target_touched": "target touched", "t_success": "t success", "t_wrong": "t wrong pick"}
    rows = [(SHORT[split], [cell(num(s["decision"][1][k]), True, f"vs {num(s['decision'][0][k])}") for k in cols])
            for split, s in an.items()]
    return table("Lift, keep / release and the matcher's confidence",
                 f"Mean action; {nv} bold, {bv} small. Lift (target on the table): share of touched targets / of "
                 "touched other objects that were lifted, share of episodes whose first lift was the target. Resolved "
                 "carries of both conditions (kept = held to the end, released = let go): release = share let go; "
                 "AUROC keep = the highest confidence in the carry (or at 1 s) separating kept from released carries "
                 "of other objects / of the target; AUROC target = the confidence separating target from other "
                 "carries. The matcher's confidence is logged for every actor, whether or not it reads it. Search "
                 "(target on the table): carries and objects touched per episode, share of episodes that touched the "
                 "target, median episode length of successes and wrong picks (s).", list(cols.values()), rows)


def use_tables(an: dict, nv: str) -> list[dict]:
    rows, gate = [], []
    lab = {"kept_target": "target kept", "released_target": "target released", "kept_other": "other kept (wrong pick)",
           "released_other": "other released"}
    for split, s in an.items():
        u = s["use"]
        if not u:
            continue
        for cond in ("present", "absent"):
            for g, name in lab.items():
                x = u.get(f"{cond}_{g}")
                if x and not (cond == "absent" and "target" in g):
                    rows.append((f"{SHORT[split]}, {'absent' if cond == 'absent' else 'on table'}: "
                                 f"{name.replace('wrong pick', 'false pick') if cond == 'absent' else name}",
                                 [f"{x['n']:,}", num(x["p0_median"]), num(x["p1_median"]), num(x["p_median"]),
                                  num(x["margin_median"]), num(x["argmax"]), num(x["conf_median"])]))
        k, a, rr = u["kept"], u["auroc"], u["release_rate"]
        gate.append((SHORT[split], [f"{k['n']:,}", f"{k['not_argmax']:,} ({k['not_argmax'] / max(k['n'], 1):.2f})",
                                    f"{k['not_argmax_target']:,}", f"{k['not_argmax_other']:,}",
                                    f"{k['argmax_other']:,}", num(rr["other_argmax"]), num(rr["other_not_argmax"]),
                                    num(rr["target_argmax"]), num(rr["target_not_argmax"]),
                                    num(a["margin_kept_vs_released"]), num(a["p_last_target_vs_other"]),
                                    num(a["conf_target_vs_other"])]))
    if not rows:
        return []
    return [table(f"Scene statistics {nv}'s actor read during its carries",
                  "Resolved carries (an object lifted, then held to the end = kept, or let go = released), mean "
                  "action. p_target: the target's softmax share among the scene's candidates; at the lift, 1 s in, "
                  "and at the last carried step (the decision). Margin: b_target minus the best other object's b. "
                  "Argmax: share with margin > 0 (the target is the scene's best match). Conf: highest confidence in "
                  "the carry. Medians.", ["n", "p lift", "p 1 s", "p last", "margin", "argmax", "conf"], rows),
            table("Does the decision follow the comparison?",
                  "Kept picks whose target was not the scene's argmax at the last carried step would have been "
                  "refused by v15's offline scene gate. Release rate by argmax: share of carries let go. AUROC: "
                  "margin separating kept from released carries; p_target and the confidence separating target from "
                  "other carries.",
                  ["kept", "not argmax", "of them target", "of them other", "other kept at argmax",
                   "release other argmax", "release other not", "release target argmax", "release target not",
                   "AUROC margin keep", "AUROC p target", "AUROC conf target"], gate)]


def main(args: list[str]) -> None:
    new_dir, base_dir, lib_path, out = map(Path, args[:4])
    names = tuple(args[4:6]) if len(args) >= 6 else ("v18", "v15")
    felt = np.load(lib_path)["felt_chamfer_aligned"] * 1000  # m -> mm
    np.fill_diagonal(felt, np.inf)
    splits = ("train", "heldout")
    an = analyse({s: load(new_dir / f"failures_{s}.npz") for s in splits},
                 {s: load(base_dir / f"failures_{s}.npz") for s in splits}, felt)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": f"{names[0]} against {names[1]}: paired episodes and the decisions",
                               "intro": [f"Same evaluation, seed and worlds as {names[1]}; mean action. Measured "
                                         "numbers only; the interpretation is in the README and the notes."],
                               "tables": tables(an, names)}, indent=1))
    (out.parent / f"{out.stem}_raw.json").write_text(json.dumps(an, indent=1))
    print(json.dumps(an, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
