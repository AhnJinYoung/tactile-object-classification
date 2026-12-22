"""Story block of v31 (`tacfind.report.story`): target finding on YCB split v2 with the large networks, compared with
v15 (the same stage, small networks, first YCB split). Laptop side, CPU (numpy, matplotlib, ffmpeg for frames).
Input: `runs/reports/<version>/` (metrics.jsonl, eval/, failures/ and, for v31 and v14, probe/probe.json). Output:
story.json and its figures in `runs/reports/v31/story/`; captions are the `story/v31/*` comments of
docs/report/notes.yaml.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tacfind.report.evaluation import load_find  # noqa: E402
from tacfind.report.failure_stats import analyse  # noqa: E402
from tacfind.report.failures import load  # noqa: E402
from tacfind.report.find_tables import SHORT, outcomes, target_objects  # noqa: E402
from tacfind.report.story_run import BIG, REF, RUN, frames_figure, smoothed  # noqa: E402
from tacfind.report.version_figs import save  # noqa: E402

PANELS = (("success_rate", "success (target picked)", "% of episodes"),
          ("wrong_pick_rate", "wrong object picked", "% of episodes"),
          ("timeout_rate", "nothing picked in 20 s", "% of episodes"),
          ("pick_precision", "precision (target picks / all picks)", "% of picks"))
CLIP_VIEWS = (0, 42, 1280, 342)  # the three camera views inside a 1280 x 720 evaluation clip


def outcome_table(evals: dict[str, dict]) -> dict:
    """Outcome shares per version and object set, mean action; `evals` = {version: {split: eval json}}."""
    rows = []
    for split, name in SHORT.items():
        for v, ev in evals.items():
            p, a = outcomes(ev[split], "present_mean"), outcomes(ev[split], "absent_mean")
            rates = [p["correct_pick"], p["wrong_pick"], p["no_pick"], a["false_pick"], a["no_pick"]]
            rows.append([f"{v}, {name}", *[f"{r['rate']:.3f}" for r in rates]])
    return {"head": ["Version, objects", "Target there: target picked", "Wrong object picked", "Nothing picked",
                     "Target not there: something picked", "Nothing picked (correct)"], "rows": rows}


def confusion_table(evals: dict[str, dict]) -> dict:
    """Confusion counts, precision, recall, F1 and accuracy, counted per episode and per lifted object."""
    rows = []
    for key, unit in (("detection", "episode"), ("decisions", "lift")):
        for split, name in SHORT.items():
            for v, ev in evals.items():
                c = ev[split]["mean"][key]
                rows.append([f"{v}, {name}", unit, *[f"{c[k]:,}" for k in ("tp", "fp", "fn", "tn")],
                             *[f"{c[k]:.3f}" for k in ("precision", "recall", "f1", "accuracy")]])
    return {"head": ["Version, objects", "Counted per", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1",
                     "Accuracy"], "rows": rows}


def curves_figure(run: list[dict], ref: list[dict], names: tuple[str, str], path: Path) -> None:
    """2 x 2 panels of `PANELS` over training: run (orange) and reference (blue), training objects solid, the
    zero-shot probes (every 10 iterations) dashed."""
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        for ax, (key, title, unit) in zip(axes.flat, PANELS):
            for rows, name, color in ((run, names[0], RUN), (ref, names[1], REF)):
                for prefix, label, style, w in (("rollout", "training objects", "-", 25),
                                                ("heldout", "zero-shot objects", "--", 5)):
                    ax.plot(*smoothed(rows, f"{prefix}/{key}", 100, w), style, color=color, lw=2.6,
                            label=f"{name}, {label}")
            ax.set(ylim=(0, 100), xlim=(0, 302), ylabel=unit)
            ax.set_title(title, loc="left")
        for ax in axes[1]:
            ax.set_xlabel("million env steps")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        save(fig, path)


def object_rates(ev: dict, split: str = "heldout") -> dict[str, dict]:
    """{object: success record {"k", "n", "rate", "ci"}} with that object as the target on the table."""
    return {o["object"]: o for o in target_objects(ev[split])}


def objects_figure(rates: dict[str, dict], path: Path) -> None:
    """Success per object that is zero-shot in both versions, with 95 % intervals; `rates` = {version: object_rates},
    run first, sorted by the run."""
    (v, run), (v_ref, ref) = rates.items()
    shared = sorted(run.keys() & ref.keys(), key=lambda o: run[o]["rate"])
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(12, 7.6))
        for recs, name, color, dy in ((run, v, RUN, 0.17), (ref, v_ref, REF, -0.17)):
            for i, o in enumerate(shared):
                r = recs[o]
                ax.plot([100 * c for c in r["ci"]], [i + dy] * 2, color=color, lw=2.4, alpha=0.6)
                ax.plot(100 * r["rate"], i + dy, "o", ms=11, color=color, label=name if i == 0 else None)
                ax.text(100 * r["ci"][1] + 1.5, i + dy, f"{100 * r['rate']:.0f} %", va="center", fontsize=13)
        ax.set_yticks(range(len(shared)), [o.replace("_", " ") for o in shared], fontsize=15)
        ax.set(xlim=(0, 100), xlabel="success, % of episodes with this object as the target")
        ax.legend(loc="lower right", frameon=False, fontsize=15)
        fig.tight_layout()
        save(fig, path)


def touch_stats(folder: Path) -> dict[str, tuple[float, float]]:
    """{zero-shot target: (share of episodes in which it was touched but nothing was picked, median over the episodes
    that touched it of the highest confidence while a pad touched it)} from failures_heldout.npz."""
    a = analyse(load(folder / "failures" / "failures_heldout.npz"))
    p, out = a["present"], {}
    for lib, name in a["names"].items():
        m = p["ep"]["target"] == lib
        if m.any():
            out[name] = (float(np.isin(p["cls"][m], ("B", "C")).mean()), float(np.nanmedian(p["d"]["conf_on_max"][m])))
    return out


def object_table(rates: dict[str, dict], stats: dict[str, dict], ref_train: dict) -> dict:
    """All zero-shot objects of the run, best first, next to the reference where the object is zero-shot there too."""
    (v, run), (v_ref, ref) = rates.items()
    rows = []
    for o in sorted(run, key=lambda o: -run[o]["rate"]):
        theirs = [f"{ref[o]['rate']:.2f}", *[f"{x:.2f}" for x in stats[v_ref][o]]] if o in ref else \
            ["was a training object" if o in ref_train else "not in its set", "-", "-"]
        ours = [f"{run[o]['rate']:.2f}", *[f"{x:.2f}" for x in stats[v][o]]]
        rows.append([o.replace("_", " "), *[c for pair in zip(ours, theirs) for c in pair]])
    return {"head": ["Object", *[f"{label}, {n}" for label in ("Success", "Touched, nothing picked",
                                                               "Highest confidence on it") for n in (v, v_ref)]],
            "rows": rows}


def probe_table(probes: dict[str, dict]) -> dict:
    """Target vs distractor AUROC of the trained confidence head and of a new linear classifier on the same frozen
    comparison features (z_diff); `probes` = {perception version: probe.json}."""
    rows = []
    for v, p in probes.items():
        values = {"trained confidence output": lambda s: s["conf_head"][v],
                  "new linear classifier, same features": lambda s: s["t2"][f"z_diff:{v}"]["linear"]["auroc"]}
        rows += [[v, label, f"{get(p['train']):.3f}", f"{get(p['heldout']):.3f}"] for label, get in values.items()]
    return {"head": ["Perception", "Who decides", "Training objects", "Zero-shot objects"], "rows": rows}


def build_v31(store: Path, ref_store: Path) -> None:
    """Figures and story.json of v31 from `store` (= runs/reports/v31), compared with v15 in `ref_store`; the
    perception probes are v31's own (v30, which it uses) and v14's (which v15 uses)."""
    from tacfind.report.versions import read_run
    out, names = store / "story", ("v31", "v15")
    out.mkdir(parents=True, exist_ok=True)
    stores = dict(zip(names, (store, ref_store)))
    evals = {v: load_find(s / "eval") for v, s in stores.items()}
    curves_figure(*[read_run(s)["rows"] for s in stores.values()], names, out / "curves.webp")
    rates = {v: object_rates(ev) for v, ev in evals.items()}
    objects_figure(rates, out / "objects.webp")
    probes = {v: json.loads((store.parent / s / "probe" / "probe.json").read_text())
              for v, s in (("v30", "v31"), ("v14", "v14"))}
    clip = lambda name: store / "eval" / "clips" / f"heldout_present_{name}.mp4"  # noqa: E731
    frames_figure([(clip("target_2"), 4.3, "success, coffee\ncan, 4.3 s:\nfingers on it"),
                   (clip("target_2"), 6.1, "6.1 s: lifted,\nthumb against\nfingers"),
                   (clip("target_2"), 8.6, "8.6 s: held at\nits lower end"),
                   (clip("none_2"), 4.2, "nothing picked,\ntoy part, 4.2 s:\nwrong box, let go"),
                   (clip("none_2"), 9.5, "9.5 s: at the\nbowl, target\nbeside the hand"),
                   (clip("none_2"), 16.4, "16.4 s: the same\nbox again"),
                   (clip("other_1"), 6.3, "wrong pick,\ntoy part, 6.3 s:\nholds the box")],
                  out / "frames.webp", box=CLIP_VIEWS)
    sections = [
        {"id": "outcomes", "heading": "Evaluation: how the episodes end", "table": outcome_table(evals)},
        {"id": "confusion", "heading": "Evaluation: confusion counts, precision, recall, F1, accuracy",
         "table": confusion_table(evals)},
        {"id": "curves", "heading": "v31 against v15 over training", "figure": "curves.webp"},
        {"id": "objects", "heading": "The nine objects neither version ever saw", "figure": "objects.webp"},
        {"id": "object_table", "heading": "All 15 zero-shot objects of v31",
         "table": object_table(rates, {v: touch_stats(s) for v, s in stores.items()},
                               object_rates(evals["v15"], "train"))},
        {"id": "probe", "heading": "Where the loss sits: telling the target from other objects (AUROC)",
         "table": probe_table(probes)},
        {"id": "frames", "heading": "What the hand does on zero-shot objects (evaluation clips, three views)",
         "figure": "frames.webp"}]
    (out / "story.json").write_text(json.dumps({"sections": sections}, indent=1))
