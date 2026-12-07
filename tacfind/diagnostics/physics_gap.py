"""Sensitivity of trained find policies to object physics they were not trained on (physics-gap check, part 2).

Reads the find evaluations (`scripts/evaluate.py --find-eval <d>/find_eval --failures <d>/failures`, mean action) of
every condition directory `<root>/<model>/<condition>/` (conditions: config overrides of `env.randomize` /
`env.objects.inertia`, see `CONDITIONS`) and writes, per model, split and condition, against `nominal`:
  outcomes - success, pick precision, correct rejection, wrong / no / false picks, other ends (wedge, physics, force);
  manipulation - touched objects lifted, carries released in the air (lowest point > 3 cm: a drop or a deliberate
    release in the air, the records cannot tell), target touched but never lifted (class B), lifted and let go (C);
  perception - the matcher's confidence 1 s into target and distractor carries, and its AUROC;
  per object - for the objects the audit (`physics_audit.py`) ranks most severe;
  exact vs legacy - per object whose simulated centre of mass is > 4 mm off the uniform solid, as k/n counts.
Rates carry 95 % Wilson intervals; a difference from nominal is marked * when a two-proportion z-test gives p < 0.05
and ** when p < 0.001 (many comparisons: read * as a hint, ** as a finding). Scenes are not paired across conditions.

    python -m tacfind.diagnostics.physics_gap runs/dev/physics_gap
"""

import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np

from tacfind.report.failures import SET_DOWN, classify, load
from tacfind.train.find_metrics import auroc, rate

CONDITIONS = {"nominal": "as trained", "com10": "CoM +10 % of length", "com20": "CoM +20 %", "com30": "CoM +30 %",
              "mass05": "mass x0.5", "mass20": "mass x2", "fric05": "friction x0.5", "fric15": "friction x1.5",
              "fricpart": "friction per hull U[0.5, 1.5]", "shell": "thin-shell inertia (hollow)",
              "exact": "exact uniform-solid inertia (MuJoCo exact instead of legacy)",
              "mix": "CoM 15 %, mass x[0.7, 1.4], friction per hull [0.6, 1.4]"}
SPLITS = {"train": "train", "test": "heldout"}


def p_two(a: dict, b: dict) -> float:
    """Two-sided p of a two-proportion z-test between rate dicts a and b."""
    if not a["n"] or not b["n"]:
        return 1.0
    pool = (a["k"] + b["k"]) / (a["n"] + b["n"])
    se = sqrt(pool * (1 - pool) * (1 / a["n"] + 1 / b["n"])) or 1e-12
    z = abs(a["k"] / a["n"] - b["k"] / b["n"]) / se
    return 1 - erf(z / sqrt(2))


def mean_ci(x: np.ndarray) -> dict:
    """Mean with a normal 95 % interval."""
    x = x[np.isfinite(x)]
    if not len(x):
        return {"mean": None, "ci": None, "n": 0}
    half = 1.96 * x.std(ddof=1) / sqrt(len(x)) if len(x) > 1 else 0.0
    return {"mean": float(x.mean()), "ci": [float(x.mean() - half), float(x.mean() + half)], "n": int(len(x))}


def tables(rec: dict) -> dict:
    """Metrics of one condition and split from its failure records (`report/failures.load`)."""
    pe, pc, ae, ac = rec["present"]["ep"], rec["present"]["carry"], rec["absent"]["ep"], rec["absent"]["carry"]
    o, cls = pe["outcome"], classify(pe, True)
    out = {"success": rate((o == 0).sum(), len(o)), "pick_precision": rate((o == 0).sum(), (o <= 1).sum()),
           "wrong_pick": rate((o == 1).sum(), len(o)), "no_pick": rate((o == 2).sum(), len(o)),
           "other_end": rate((o == 3).sum(), len(o)), "correct_rejection": rate((ae["outcome"] == 2).sum(),
                                                                                len(ae["outcome"])),
           "touched_not_lifted_B": rate((cls == "B").sum(), len(o)),
           "lifted_let_go_C": rate((cls == "C").sum(), len(o))}
    touched = np.concatenate([e["t_touch"][e["scene"] >= 0] >= 0 for e in (pe, ae)])
    lifted = np.concatenate([e["t_lift"][e["scene"] >= 0] >= 0 for e in (pe, ae)])
    out["touched_lifted"] = rate((touched & lifted).sum(), touched.sum())
    carries = {k: np.concatenate([pc[k], ac[k]]) for k in ("accepted", "unresolved", "h_release", "is_target", "conf1")}
    released = ~carries["accepted"] & ~carries["unresolved"]
    out["carry_released_in_air"] = rate((released & (carries["h_release"] > SET_DOWN)).sum(), len(released))
    tgt = pc["is_target"]
    out["target_carry_released_in_air"] = rate((~pc["accepted"] & ~pc["unresolved"] & tgt
                                               & (pc["h_release"] > SET_DOWN)).sum(), tgt.sum())
    out["conf_target_carry"] = mean_ci(pc["conf1"][tgt])
    out["conf_distractor_carry"] = mean_ci(carries["conf1"][~carries["is_target"]])
    out["auroc_carry"] = auroc(carries["conf1"], carries["is_target"])
    return out


def per_object(rec: dict, names: list[str]) -> dict:
    """{object: success as target, touched -> lifted, carries released in the air, confidence as a carried target}."""
    lib = {v: k for k, v in rec["names"].items()}
    pe, pc = rec["present"]["ep"], rec["present"]["carry"]
    out = {}
    for name in (n for n in names if n in lib):
        j, eps = lib[name], [rec[c]["ep"] for c in ("present", "absent")]
        is_t = pe["target"] == j
        on = [(e["scene"] == j) & (e["t_touch"] >= 0) for e in eps]
        lifted = sum(int((m & (e["t_lift"] >= 0)).sum()) for m, e in zip(on, eps))
        car = [rec[c]["carry"] for c in ("present", "absent")]
        mine = [c["object"] == j for c in car]
        rel = sum(int((m & ~c["accepted"] & ~c["unresolved"] & (c["h_release"] > SET_DOWN)).sum())
                  for m, c in zip(mine, car))
        out[name] = {"success_as_target": rate((pe["outcome"][is_t] == 0).sum(), is_t.sum()),
                     "touched_lifted": rate(lifted, sum(int(m.sum()) for m in on)),
                     "released_in_air": rate(rel, sum(int(m.sum()) for m in mine)),
                     "conf_as_target_carry": mean_ci(pc["conf1"][(pc["object"] == j) & pc["is_target"]])}
    return out


def mark(cur: dict, ref: dict) -> str:
    """Significance mark of a rate against nominal."""
    if not isinstance(cur, dict) or "k" not in cur:
        return ""
    p = p_two(cur, ref)
    return "**" if p < 1e-3 else "*" if p < 0.05 else ""


def fmt(v) -> str:
    if isinstance(v, dict) and "k" in v:
        return "n/a" if v["rate"] is None else f"{v['rate']:.3f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"
    if isinstance(v, dict):
        return "n/a" if v["mean"] is None else f"{v['mean']:.3f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"
    return "n/a" if v is None else f"{v:.3f}"


def markdown(res: dict) -> str:
    """One table per model and split: rows = metrics, columns = conditions."""
    out = []
    for model, by_split in res.items():
        for split, by_cond in by_split.items():
            conds = list(by_cond)
            out.append(f"\n### {model}, {split} objects (mean action, 128 worlds x 8 episodes per scene type)\n")
            out.append("| metric | " + " | ".join(conds) + " |\n" + "|---" * (len(conds) + 1) + "|\n")
            for key in by_cond["nominal"]["metrics"]:
                ref = by_cond["nominal"]["metrics"][key]
                out.append(f"| {key} | " + " | ".join(
                    fmt(by_cond[c]["metrics"][key]) + mark(by_cond[c]["metrics"][key], ref) for c in conds) + " |\n")
            out.append("\nPer object (touched -> lifted / success as target / carries released in the air, n as "
                       "target):\n\n| object | " + " | ".join(conds) + " |\n" + "|---" * (len(conds) + 1) + "|\n")
            r2 = lambda v: "n/a" if v["rate"] is None else f"{v['rate']:.2f}"  # noqa: E731
            for name in by_cond["nominal"]["severe"]:
                ref = by_cond["nominal"]["objects"][name]
                cells = [by_cond[c]["objects"].get(name) for c in conds]
                out.append(f"| {name} | " + " | ".join(
                    f"{r2(v['touched_lifted'])}{mark(v['touched_lifted'], ref['touched_lifted'])} / "
                    f"{r2(v['success_as_target'])} / {r2(v['released_in_air'])} ({v['success_as_target']['n']})"
                    if v else "n/a" for v in cells) + " |\n")
    return "".join(out)


def inertia_markdown(res: dict, offset_mm: dict) -> str:
    """Legacy (nominal) against exact inertia, per object whose simulated centre of mass is > 4 mm off the uniform
    solid: success as target, touched -> lifted, carries released in the air, each as k/n per model and pooled
    over the models (scenes are not paired: the rollouts diverge, so the targets differ episode by episode)."""
    out = ["\n## exact vs legacy inertia, objects whose simulated CoM is > 4 mm off the uniform solid\n\n"
           "Cells: legacy -> exact as k/n; * / ** = z-test p < 0.05 / 0.001; (few) = fewer than 20 in either.\n"]
    keys = ("success_as_target", "touched_lifted", "released_in_air")
    rows = {}  # (block, object) -> (split, {key: (legacy, exact)})
    for model, by_split in res.items():
        for split, by_cond in by_split.items():
            for name in (n for n in offset_mm if "exact" in by_cond and n in by_cond["nominal"]["objects"]):
                a, b = by_cond["nominal"]["objects"][name], by_cond["exact"]["objects"][name]
                rows[model, name] = split, {k: (a[k], b[k]) for k in keys}
                _, pool = rows.setdefault(("both models pooled", name), (split, {k: ({"k": 0, "n": 0},) * 2
                                                                                  for k in keys}))
                for k in keys:  # pooled counts: k and n summed over the models
                    pool[k] = tuple({"k": p["k"] + v[k]["k"], "n": p["n"] + v[k]["n"]} for p, v in zip(pool[k], (a, b)))
    kn = lambda v: f"{v['k']}/{v['n']}"  # noqa: E731
    for block in sorted(dict.fromkeys(m for m, _ in rows), key=lambda m: m.startswith("both")):
        out.append(f"\n### {block}\n\n| object | split | CoM offset mm | success as target | touched -> lifted | "
                   "carries released in the air |\n|---|---|---|---|---|---|\n")
        for name in (n for n in offset_mm if (block, n) in rows):
            split, cells = rows[block, name]
            out.append(f"| {name} | {split} | {offset_mm[name]:.1f} | " + " | ".join(
                f"{kn(a)} -> {kn(b)}{mark(b, a)}" + (" (few)" if min(a["n"], b["n"]) < 20 else "")
                for a, b in cells.values()) + " |\n")
    return "".join(out)


def main(root: Path) -> None:
    audit = json.loads((root / "audit" / "audit.json").read_text())
    offset_mm = {r["object"]: r["sim_vs_uniform"][0] for r in audit["rows"]
                 if r["object"] in audit["summary"]["sim_com_off_uniform_above_4mm_objects"]}
    severe = [r["object"] for r in audit["rows"] if r["stiffness"] != "deformable"][:14]
    res = {}
    for mdir in sorted(d for d in root.iterdir() if (d / "nominal").is_dir()):
        for split, tag in SPLITS.items():
            for cond in CONDITIONS:
                f = mdir / cond / "failures" / f"failures_{tag}.npz"
                if f.exists():
                    rec = load(f)
                    res.setdefault(mdir.name, {}).setdefault(split, {})[cond] = {
                        "label": CONDITIONS[cond], "metrics": tables(rec), "severe": [n for n in severe if n in
                                                                                      rec["names"].values()],
                        "objects": per_object(rec, list(dict.fromkeys(severe + list(offset_mm))))}
    text = markdown(res) + inertia_markdown(res, dict(sorted(offset_mm.items(), key=lambda kv: -kv[1])))
    (root / "physics_gap.json").write_text(json.dumps(res, indent=1))
    (root / "physics_gap.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
