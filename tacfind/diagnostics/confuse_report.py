"""Confusability and pick operating point of a find run (numpy + matplotlib, CPU; runs on fetched files):

    python -m tacfind.diagnostics.confuse_report <confusability dir> <failures dir> --gate <pick-gate dir> --out <dir>

Reads the confusability data (`confusability.py`), the failure records (`find_failures.py`) and the pick-gate records
(`pick_gate.py`); writes <out>/confusability.json and the figures (`confuse_figures.py`). Pair analysis:
`confuse_pairs.py`, `confuse_errors.py`; operating point: `gate_report.py`.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tacfind.diagnostics import confuse_errors as ce
from tacfind.diagnostics import gate_report as gr
from tacfind.diagnostics.confuse_figures import figures
from tacfind.diagnostics.confuse_pairs import groups, split_data, spearman
from tacfind.diagnostics.scene_gate import scene_analysis
from tacfind.report.failures import load

DELTA = 4.0  # mm: felt-shape distance below which a pair is "inherently ambiguous" (~ the median hull-vs-scan gap)
PROBE_OK = 0.1  # touch-probe pair confusion at or below which a pair is "separable by touch"
DELTAS, PROBE_OKS = (3.0, 4.0, 5.0, 6.0, 8.0), (0.05, 0.1, 0.2)
SPLITS = {"train": "training objects", "heldout": "zero-shot objects"}


def latent_vs_geometry(sd: dict, far: float = 10.0) -> dict:
    """Rank correlations of the shape-code similarities with the geometric distances; the pairs the encoder
    collapses (latent cosine in the top 5 % but felt shape >= `far` mm apart) and the near-identical pairs."""
    n = len(sd["names"])
    iu = np.triu_indices(n, 1)
    cos, tok = sd["latent_cos"][iu], sd["token_dist"][iu]
    out = {f"spearman_cos_vs_{k}": spearman(cos, -sd[k][iu]) for k in ("felt_aligned", "vis_aligned", "vis_shape")}
    out["spearman_token_vs_felt_aligned"] = spearman(tok, sd["felt_aligned"][iu])
    q95 = np.quantile(cos, 0.95)
    pair = lambda i, j: {"a": sd["names"][i], "b": sd["names"][j],  # noqa: E731
                         **{k: float(sd[k][i, j]) for k in ("felt_aligned", "latent_cos", "d_extent_max")}}
    collapsed = [k for k in np.argsort(-cos) if cos[k] >= q95 and sd["felt_aligned"][iu][k] >= far]
    identical = [k for k in np.argsort(sd["felt_aligned"][iu]) if sd["felt_aligned"][iu][k] < DELTA]
    return out | {"cos_q95": float(q95), "collapsed": [pair(iu[0][k], iu[1][k]) for k in collapsed[:10]],
                  "near_identical": [pair(iu[0][k], iu[1][k]) for k in identical]}


def touch_summary(conf_dir: Path, split: str) -> dict:
    """Top-1 and balanced accuracy of every touch head on the test worlds, with the sample counts."""
    t = json.loads((conf_dir / f"touch_{split}.json").read_text())
    heads = {k: {"top1": v["top1"], "balanced": v["balanced"]} for k, v in t.items() if isinstance(v, dict)
             and "top1" in v}
    return {"heads": heads, "n": t["n"], "n_test": t["n_test"], "chance": 1 / len(t["counts"]),
            "conf_auroc_grasp_mean": float(np.nanmean(t["conf_auroc_grasp"])), "n_grasp": t["n_grasp"]}


def size_match(sd: dict, tol: float = 5.0) -> dict:
    """Among the pairs separable by felt shape (>= DELTA): pooled error rate of size-matched pairs (middle extent,
    smallest extent, largest radius within `tol` mm) vs the others, and the rank correlation over the pairs."""
    picks = sd["picks_present"] + sd["picks_absent"]
    exposed = sd["exposed_present"] + sd["exposed_absent"]
    sep = (sd["felt_aligned"] >= DELTA) & ~np.eye(len(picks), dtype=bool)
    out = {}
    for key in ("d_extent_mid", "d_extent_min", "d_radius", "d_extent_max"):
        m = sd[key] < tol
        rate = lambda s: float(picks[s].sum() / max(exposed[s].sum(), 1))  # noqa: E731
        ok = sep & (exposed >= 20)
        out[key] = {"matched": rate(sep & m), "other": rate(sep & ~m), "matched_pairs": int((sep & m).sum()),
                    "spearman": spearman(sd[key][ok], picks[ok] / exposed[ok])}
    return out


def case(sd: dict, target: str, picked_prefix: str) -> list[dict]:
    """Every pair (target, an object whose name contains `picked_prefix`) with all its numbers (the user's case)."""
    if target not in sd["names"]:
        return []
    y = sd["names"].index(target)
    rows = []
    for x, name in enumerate(sd["names"]):
        if picked_prefix in name and x != y:
            rows.append({"target": target, "other": name, "false_picks": int(sd["picks_absent"][y, x]),
                         "absent_exposed": int(sd["exposed_absent"][y, x]),
                         "wrong_picks": int(sd["picks_present"][y, x]),
                         "present_exposed": int(sd["exposed_present"][y, x]),
                         **{k: float(ce.pair_value(sd, k)[y, x]) for k in ce.DISTANCES},
                         "extents_mm": [sd["lib"]["felt_extents"][sd["ids"][i]].round(4).tolist() for i in (y, x)]})
    return rows


def pairs_part(conf_dir: Path, fail_dir: Path, split: str) -> tuple[dict, dict]:
    """Every pair-level result of one split; returns (json, split data for the figures)."""
    sd = split_data(conf_dir, fail_dir, split)
    cls = ce.classify_errors(sd, DELTA, PROBE_OK)
    res = {"latent": latent_vs_geometry(sd), "touch": touch_summary(conf_dir, split), "errors": cls,
           "error_sensitivity": {f"{d:g}mm_{p:g}": ce.classify_errors(sd, d, p) for d in DELTAS for p in PROBE_OKS},
           "ceilings": ce.ceilings(sd, cls), "error_vs_distance": ce.error_vs_distance(sd),
           "top_pairs": ce.top_pairs(sd), "size_match": size_match(sd),
           "lookalikes": {f"{d:g}": ce.lookalikes(sd, d) for d in DELTAS},
           "groups": {f"{d:g}": [[sd["names"][i] for i in g] for g in groups(sd["felt_aligned"], d)] for d in DELTAS},
           "cases": case(sd, "tennis_ball", "cups") + case(sd, "orange", "baseball") + case(sd, "baseball", "orange")}
    return res, sd


def gate_part(fail_dir: Path, gate_dir: Path | None, split: str, sd: dict) -> dict:
    """Distributions, calibration, offline sweeps (failure records: at pick, max, 1 s; gate tau-0 records: mean,
    last 1 s) with bootstrap intervals, Platt transfer, the relative statistic and the closed-loop gate table."""
    rec = load(fail_dir / f"failures_{split}.npz")
    g = gr.carry_groups(rec)
    res = {"dist": gr.distributions(g, ["conf0", "conf1", "conf_max"]), "reliability": gr.reliability(g, "conf_max"),
           "after_release": {k: v.tolist() for k, v in gr.after_release(rec).items()}, "sweeps": {}}
    sources = {"conf_end": rec, "conf_max": rec, "conf1": rec}
    zero = next((gate_dir / f for f in (f"gate_{split}_now_0.npz", f"gate_{split}_0.npz")
                 if (gate_dir / f).exists()), None) if gate_dir else None
    if zero:
        rec0 = load(zero)
        g0 = gr.carry_groups(rec0)
        res["dist_gate0"] = gr.distributions(g0, ["conf_end", "conf_mean", "conf_last1"])
        res["reliability_end"] = gr.reliability(g0, "conf_end")
        sources |= {"conf_mean": rec0, "conf_last1": rec0}
    for stat, r in sources.items():
        curves = gr.sweep(r, stat)
        res["sweeps"][stat] = {m: {"points": gr.operating_points(c), "curve": {k: v.round(4).tolist()
                                                                                for k, v in c.items()}}
                               for m, c in curves.items()}
        res["sweeps"][stat]["bootstrap_optimistic"] = gr.bootstrap(r, stat, "optimistic")
    rel = gr.sweep(rec, "rel", s_p=gr.relative_stat(rec, "present"), s_a=gr.relative_stat(rec, "absent"))
    res["relative"] = {m: gr.operating_points(c) for m, c in rel.items()}
    res["size_matched_conf"] = size_matched_conf(rec, sd)
    scene = gate_dir / f"gate_{split}_now_scene_off.npz" if gate_dir else None
    if scene and scene.exists():
        rs = load(scene)
        pos = np.full(sd["ids"].max() + 1, -1)
        pos[sd["ids"]] = np.arange(len(sd["ids"]))
        flags = [ce.lookalike_flags(sd, rs[c]["ep"], DELTA) > 0 for c in ("present", "absent")]
        res["scene"] = scene_analysis(rs, pos, *flags)
    for name, f in (("closed_loop", f"gate_{split}_now.json"), ("closed_loop", f"gate_{split}.json"),
                    ("closed_loop_margin", f"gate_{split}_margin_scene.json")):
        if gate_dir and (gate_dir / f).exists() and name not in res:
            res[name] = json.loads((gate_dir / f).read_text())
    return res


def size_matched_conf(rec: dict, sd: dict, tol: float = 5.0) -> dict:
    """Confidence at the lift, 1 s and max over the carry of the wrong / false picks of size-matched (middle extent
    within `tol` mm, felt shape >= DELTA apart) vs other separable pairs."""
    pos = np.full(sd["ids"].max() + 1, -1)
    pos[sd["ids"]] = np.arange(len(sd["ids"]))
    rows = {"matched": [], "other": []}
    for cond in ("present", "absent"):
        ep, c = rec[cond]["ep"], rec[cond]["carry"]
        key = {(int(w), int(e)): i for i, (w, e) in enumerate(zip(ep["world"], ep["ep"]))}
        m = c["accepted"] & ~c["is_target"]
        for w, e, obj, cm in zip(c["world"][m], c["ep"][m], c["object"][m], c["conf_max"][m]):
            y, x = pos[ep["target"][key[(int(w), int(e))]]], pos[obj]
            if sd["felt_aligned"][y, x] >= DELTA:
                rows["matched" if sd["d_extent_mid"][y, x] < tol else "other"].append(cm)
    return {k: {"n": len(v), "median_conf_max": float(np.median(v)) if v else None} for k, v in rows.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conf_dir", type=Path)
    ap.add_argument("fail_dir", type=Path)
    ap.add_argument("--gate", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res, data = {"settings": {"delta_mm": DELTA, "probe_ok": PROBE_OK, "probe_heads": ce.PROBE_HEADS}}, {}
    for split in SPLITS:
        res[split], data[split] = pairs_part(args.conf_dir, args.fail_dir, split)
        res[split]["gate"] = gate_part(args.fail_dir, args.gate, split, data[split])
    res["gate_transfer"] = gr.transfer(*(load(args.fail_dir / f"failures_{s}.npz") for s in ("train", "heldout")))
    (args.out / "confusability.json").write_text(json.dumps(res, indent=1, default=float))
    figures(res, data, args.out)


if __name__ == "__main__":
    main()
