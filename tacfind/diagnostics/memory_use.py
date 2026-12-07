"""Why v19's spatial memory did not raise success (numpy, CPU): reads the failure records with the search / grid trace
(`memory_trace.py`) of the full v19 evaluation and of the reduced memory probes (v15 without memory, v19 with its
memory and with the memory input ablated), and the first-layer column norms; writes the tables as a detail section of
v19's Evaluation block and the raw numbers for the README:

    python -m tacfind.diagnostics.memory_use <report store> <out.json> [version]

Store layout: failures/failures_<split>.npz (full evaluation), memprobe/<probe>/failures_<split>.npz with probe in
`PROBES`, memprobe/weights_<v19|v15>.json, config.yaml (grid geometry). Without memprobe/ (a later memory run such as
v20) only the full-evaluation tables (c)-(e) are written. Measured numbers only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from tacfind.report.failures import classify, derived, load
from tacfind.report.find_tables import SHORT, cell, num, table

SPLITS = ("train", "heldout")
PROBES = {"v15": "v15, no memory", "none": "v19, memory", "zero": "v19, block zeroed",
          "reset": "v19, block frozen at reset", "time_left": "v19, reset + time left live",
          "cells": "v19, reset + hand xy, time left live"}
GRID = 8
STRONG = 0.5  # conf_max of a "strong" best cell, as in memory_trace


def geometry(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Lower corner (2,) and cell size (2,) of the grid, m (the object zone plus 5 cm on each side)."""
    size = np.array(cfg["env"]["zone"]["size"], float) + 0.1
    return np.array(cfg["env"]["zone"]["center"], float) - size / 2, size / GRID


def footprint(xy: np.ndarray, r: np.ndarray, lo: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """(..., G^2) cells a disc (centre xy (..., 2), radius r (...)) overlaps; cell i * G + j, i along x."""
    i = np.arange(GRID)
    lox, loy = lo[0] + i * cs[0], lo[1] + i * cs[1]  # (G,)
    dx = np.maximum(np.maximum(lox - xy[..., :1], 0), xy[..., :1] - (lox + cs[0]))  # (..., G)
    dy = np.maximum(np.maximum(loy - xy[..., 1:], 0), xy[..., 1:] - (loy + cs[1]))
    d = np.sqrt(dx[..., :, None] ** 2 + dy[..., None, :] ** 2)  # (..., G, G)
    return (d <= r[..., None, None]).reshape(*r.shape, GRID * GRID)


def frac(m: np.ndarray, of: np.ndarray | None = None) -> float | None:
    """Share of True in m (within `of`), None when empty."""
    m = m if of is None else m[of]
    return float(m.mean()) if m.size else None


def mean(x: np.ndarray, of: np.ndarray | None = None) -> float | None:
    x = np.asarray(x, float) if of is None else np.asarray(x, float)[of]
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else None


def med(x: np.ndarray, of: np.ndarray | None = None) -> float | None:
    x = np.asarray(x, float) if of is None else np.asarray(x, float)[of]
    x = x[~np.isnan(x)]
    return float(np.median(x)) if x.size else None


def search(ep: dict) -> dict:
    """Outcome, coverage and search numbers of the present episodes of one record."""
    cls, d, n = classify(ep, True), derived(ep), len(ep["outcome"])
    rows, pick = np.arange(n), ep["outcome"] <= 1
    t_pick = ep["t_lift"][rows, ep["picked_slot"].clip(min=0)]
    before = ((ep["t_touch"] >= 0) & (ep["t_touch"] <= t_pick[:, None] + 1e-6)).sum(1)
    rejected, strong = ep["m_rejected"].any(1), ep["m_conf"].astype(float).max(1) >= STRONG
    left = ep["m_best_left"] > 0
    return {"n": n, "success": frac(ep["outcome"] == 0), "wrong": frac(ep["outcome"] == 1),
            "timeout": frac(ep["outcome"] == 2), "A": frac(cls == "A"), "D": frac(cls == "D"),
            "visited": mean(ep["m_visited"].mean(1)), "visited_ok": mean(ep["m_visited"].mean(1), cls == "ok"),
            "visited_A": mean(ep["m_visited"].mean(1), cls == "A"), "contact_cells": mean(ep["m_contact"].sum(1)),
            "touched": mean(ep["touched"]), "touched_before_pick": mean(before, pick),
            "relifts": mean((ep["n_lift"] - 1).clip(min=0).sum(1)), "rej_episodes": frac(rejected),
            "rej_entries": mean(ep["m_rej_entries"], rejected),
            "rej_reentered": frac(ep["m_rej_entries"] > 0, rejected),
            "strong": frac(strong), "best_left": frac(left, strong), "best_back": frac(ep["m_best_back"] > 0, left),
            "lift_at_best": float(ep["m_lifts_best"].sum() / max(ep["m_lifts"].sum(), 1)),
            "t_touch_target": med(d["t_touch"], ~np.isnan(d["t_touch"]))}


def carry_paint(ep: dict, lo: np.ndarray, cs: np.ndarray) -> dict:
    """How much of the contact / conf_max map was painted during the actor's own carries, and where the best cell is
    relative to the objects' start positions (privileged, analysis only)."""
    d, n = derived(ep), len(ep["outcome"])
    rows, valid = np.arange(n), ep["scene"] >= 0
    foot = footprint(ep["pos0"][..., :2], ep["radius"], lo, cs) & valid[..., None]  # (n, K, G^2)
    conf = ep["m_conf"].astype(float)
    best, best_conf = conf.argmax(1), conf.max(1)
    has_best, ts = best_conf > 0, d["slot"]
    on_target = foot[rows, ts.clip(min=0), best] & (ts >= 0)
    on_any = foot[rows, :, best].any(1)
    touched = ep["target_touched"] & has_best
    felt = conf > 0
    contact = ep["m_contact"]
    out = {"paint_share": float(ep["m_paint"].sum() / max(contact.sum(), 1)),
           "conf_carry_share": float((ep["m_conf_carry"] & felt).sum() / max(felt.sum(), 1)),
           "off_objects": float((contact & ~foot.any(1)).sum() / max(contact.sum(), 1)),
           "best_from_carry": frac(ep["m_conf_carry"][rows, best], has_best)}
    for tag, m in (("touched", touched), ("touched_strong", touched & (best_conf >= STRONG))):
        out |= {f"{tag}_n": int(m.sum()), f"best_on_target_{tag}": frac(on_target, m),
                f"best_on_other_{tag}": frac(on_any & ~on_target, m), f"best_on_none_{tag}": frac(~on_any, m)}
    return out


def bonus(ep: dict, cap: float = 0.6) -> dict:
    """New-cell bonus earned per episode against its cap, and when in the episode."""
    cls, paid = classify(ep, True), ep["m_paid"]
    bins = ep["m_paid_bins"].sum(0) / max(paid.sum(), 1e-9)
    capped = paid >= cap - 1e-6
    return {"paid": mean(paid), "paid_ok": mean(paid, cls == "ok"), "paid_A": mean(paid, cls == "A"),
            "capped": frac(capped), "capped_A": frac(capped, cls == "A"), "t_cap": med(ep["m_t_cap"], capped),
            "bins": bins.round(3).tolist()}


def never_reached(ep: dict, lo: np.ndarray, cs: np.ndarray, zone: dict) -> dict:
    """Class A episodes: was the target inside the grid and the zone, how close did the tcp / hand get."""
    cls, d, n = classify(ep, True), derived(ep), len(ep["outcome"])
    a, ok, rows, ts = cls == "A", cls == "ok", np.arange(n), d["slot"].clip(min=0)
    xy = ep["pos0"][rows, ts, :2]
    lo_z = np.array(zone["center"]) - np.array(zone["size"]) / 2
    in_grid = ((xy >= lo) & (xy < lo + GRID * cs)).all(1)
    in_zone = ((xy >= lo_z) & (xy <= lo_z + np.array(zone["size"]))).all(1)
    foot = footprint(xy, ep["radius"][rows, ts], lo, cs)
    over = (foot & ep["m_visited"]).any(1)
    dist = ep["m_dist"]
    return {"n": int(a.sum()), "in_grid": frac(in_grid, a), "in_zone": frac(in_zone, a),
            "approach_A": med(d["approach"], a), "approach_ok": med(d["approach"], ok),
            "within_5cm": frac(d["approach"] < 0.05, a), "searched_over": frac(over, a),
            "touched_any": frac(ep["touched"] > 0, a), "searching_end": frac(ep["bins"][:, 3] > 0, a),
            "dist_A": [med(dist[:, k], a) for k in (0, 5, 10, 15, 19)],
            "dist_ok": [med(dist[:, k], ok) for k in (0, 5, 10, 15, 19)]}


def analyse(store: Path) -> dict:
    """All numbers of the section, per split."""
    cfg = yaml.safe_load((store / "config.yaml").read_text())
    lo, cs = geometry(cfg)
    w = {v: store / "memprobe" / f"weights_{v}.json" for v in ("v19", "v15")}
    out = {"weights": {v: json.loads(f.read_text()) for v, f in w.items()} if all(f.is_file() for f in w.values())
           else None}
    for split in SPLITS:
        ep = load(store / "failures" / f"failures_{split}.npz")["present"]["ep"]
        probes = {p: load(f)["present"]["ep"] for p in PROBES
                  if (f := store / "memprobe" / p / f"failures_{split}.npz").is_file()}
        out[split] = {"full": search(ep) | carry_paint(ep, lo, cs) | bonus(ep, cfg["policy"]["memory"]["cell_cap"]),
                      "never_reached": never_reached(ep, lo, cs, cfg["env"]["zone"]),
                      "probes": {p: search(e) for p, e in probes.items()}}
    return out


def pair(an: dict, f, d: int = 2, key: bool = True) -> list:
    """One cell "training / zero-shot" of the value f(split numbers)."""
    return [cell(" / ".join(num(f(an[s]), d) for s in SPLITS), key)]


def tables(an: dict, version: str = "v19") -> list[dict]:
    """The page tables of `analyse` (`version` labels the full-evaluation tables)."""
    return (probe_tables(an) if an["weights"] else []) + full_tables(an, version)


def probe_tables(an: dict) -> list[dict]:
    """(a) weights and ablations, (b) search against v15: v19's memory probes."""
    w19, w15 = an["weights"]["v19"], an["weights"]["v15"]
    rows = [(g, [cell(num(w19["actor"][g]["mean_col"]), True), num(w19["critic"][g]["mean_col"]),
                 num(w15["actor"][g]["mean_col"]) if g in w15["actor"] else "-", str(w19["actor"][g]["cols"])])
            for g in w19["actor"]]
    out = [table("(a) First-layer weights per input group", "Mean L2 norm of the first-layer weight columns of each "
                 "input group (v19 last checkpoint; v15 for comparison). z_diff, the confidence and every memory "
                 "column started at zero (widened from the blind v12 policy); o_t and z_touch were inherited from v12.",
                 ["v19 actor", "v19 critic", "v15 actor", "columns"], rows)]
    head = ["success", "wrong pick", "timeout", "A: never reached", "visited cells", "objects touched"]
    keys = ("success", "wrong", "timeout", "A", "visited", "touched")
    rows = [(lab, [cell(" / ".join(num(an[s]["probes"][p][k]) for s in SPLITS), p != "v15") for k in keys])
            for p, lab in PROBES.items() if all(p in an[s]["probes"] for s in SPLITS)]
    n = an[SPLITS[0]]["probes"].get("none", {}).get("n", 0)
    out.append(table("(a) Memory input ablated at evaluation time", f"Reduced evaluation: mean action, target on the "
                     f"table, {n:,} episodes per split (128 worlds x 8, seed 0), training / zero-shot objects. The "
                     "grid still runs; only what the actor reads changes. visited cells: fraction of the 64 grid cells "
                     "searched by the episode end (v15: the same grid driven by its own pads).", head, rows))
    keys = [("objects touched", "touched"), ("objects touched before the pick (picks)", "touched_before_pick"),
            ("re-lifts of an already lifted object", "relifts"), ("episodes with a set-down cell", "rej_episodes"),
            ("... re-entered a set-down cell", "rej_reentered"), ("episodes with a best cell >= 0.5", "strong"),
            ("... left it (not carrying)", "best_left"), ("... and came back", "best_back"),
            ("lifts at the best cell", "lift_at_best"), ("visited cells, successes", "visited_ok"),
            ("visited cells, class A", "visited_A"), ("median time to touch the target, s", "t_touch_target")]
    both = all({"v15", "none"} <= set(an[s]["probes"]) for s in SPLITS)
    rows = [(lab, [cell(" / ".join(num(an[s]["probes"][p][k]) for s in SPLITS), p == "none")
                   for p in ("none", "v15")]) for lab, k in keys if both]
    out.append(table("(b) Search behaviour, v19 against v15", "Reduced evaluation as above (v19 with its memory, v15 "
                     "without), training / zero-shot objects. 'Set-down cell': a cell where the actor's own lift state "
                     "ended a carry; 'best cell': the cell of the highest matcher confidence felt so far.",
                     ["v19", "v15"], rows))
    return out


def full_tables(an: dict, version: str) -> list[dict]:
    """(c) carry paint, (d) new-cell bonus, (e) never reached: the full evaluation's failure records."""
    out = []
    f = lambda k: lambda s: s["full"][k]  # noqa: E731
    rows = [("contact cells painted during a carry", pair(an, f("paint_share"))),
            ("conf_max cells last raised during a carry", pair(an, f("conf_carry_share"))),
            ("contact cells off every object's start footprint", pair(an, f("off_objects"))),
            ("best cell raised during a carry", pair(an, f("best_from_carry"))),
            ("target touched: best cell on the target", pair(an, f("best_on_target_touched"))),
            ("... on another object", pair(an, f("best_on_other_touched"))),
            ("... on no object", pair(an, f("best_on_none_touched"))),
            ("target touched, best >= 0.5: best cell on the target", pair(an, f("best_on_target_touched_strong"))),
            ("... on another object", pair(an, f("best_on_other_touched_strong"))),
            ("... on no object", pair(an, f("best_on_none_touched_strong")))]
    out.append(table("(c) The carry-path flaw", "Full evaluation (4,096 episodes per split, target on the table), "
                     "grids at the episode end. A carry: the actor's own lift state (pinch raised 3 cm, any pad still "
                     "touching). Footprint: grid cells overlapped by an object's bounding circle at its start position "
                     "(privileged, analysis only).", ["training / zero-shot"], rows))
    b = lambda k: lambda s: s["full"][k]  # noqa: E731
    rows = [("bonus per episode", pair(an, b("paid"))), ("... successes", pair(an, b("paid_ok"))),
            ("... class A", pair(an, b("paid_A"))), ("episodes at the cap (0.6)", pair(an, b("capped"))),
            ("class A episodes at the cap", pair(an, b("capped_A"))),
            ("median time the cap was reached, s", pair(an, b("t_cap"), 1))]
    rows += [(f"share earned in {5 * i}-{5 * i + 5} s", pair(an, lambda s, i=i: s["full"]["bins"][i]))
             for i in range(4)]
    out.append(table("(d) The new-cell bonus", "0.03 per newly searched cell, at most 0.6 per episode, none once the "
                     "target was held; a success pays +10. Full evaluation, recomputed from the grid (the evaluation "
                     "itself pays no reward).", ["training / zero-shot"], rows))
    a = lambda k: lambda s: s["never_reached"][k]  # noqa: E731
    rows = [("class A episodes", [cell(" / ".join(str(an[s]["never_reached"]["n"]) for s in SPLITS))]),
            ("target start inside the grid", pair(an, a("in_grid"))),
            ("target start inside the object zone", pair(an, a("in_zone"))),
            ("closest tcp approach to the target's surface, m (A)", pair(an, a("approach_A"), 3)),
            ("... successes", pair(an, a("approach_ok"), 3)),
            ("A: tcp came within 5 cm of the target", pair(an, a("within_5cm"))),
            ("A: hand searched low over a cell of the target", pair(an, a("searched_over"))),
            ("A: touched any object", pair(an, a("touched_any"))),
            ("A: still in contact in the last 5 s", pair(an, a("searching_end")))]
    dist = lambda s, i: f"{num(s['never_reached']['dist_A'][i])}, {num(s['never_reached']['dist_ok'][i])}"  # noqa
    rows += [(f"median hand-target distance at {t} s, m (A, successes)",
              [cell(" / ".join(dist(an[s], i) for s in SPLITS))]) for i, t in enumerate((0, 5, 10, 15, 19))]
    out.append(table("(e) Never reached the target (class A)", f"Full evaluation, {version}. Distances in the base frame's "
                     "xy plane (hand = mean pad position); a success's distance is undefined after its end (median of "
                     "the episodes still running).", ["training / zero-shot"], rows))
    return out


def main(args: list[str]) -> None:
    store, out, version = Path(args[0]), Path(args[1]), args[2] if len(args) > 2 else "v19"
    an = analyse(store)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Why the memory did not raise success", "intro": [
        "Measured numbers only; the interpretation is in the README and the notes. Training / zero-shot objects in "
        "every cell."], "tables": tables(an, version)}, indent=1))
    (store / "memprobe").mkdir(exist_ok=True)
    (store / "memprobe" / "memory_use_raw.json").write_text(json.dumps(an, indent=1))
    print(json.dumps({k: v for k, v in an.items() if k != "weights"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
