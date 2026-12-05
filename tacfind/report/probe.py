"""Probe block of a version's report ("Probe: linear and k-NN heads on frozen features"): the results of
`scripts/evaluate.py --probe` (`tacfind/train/probe_features.py`), one probe.json for both splits.

The file is copied into the report store, `runs/reports/<version>/probe/` (git-ignored), by
    python -m tacfind.report.probe <version> <probe dir>
and picked up by `tacfind.report.versions` whenever that folder holds probe.json: the tables go into the page data,
the four figures (per-object accuracy, the two confusion matrices, top-1 by contact time) are drawn here, in the
report's matplotlib style, and published next to the page. The probe run writes the same figures beside its JSON.
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tacfind.report.configs import REPO
from tacfind.report.perception_figs import BINS, chance
from tacfind.report.progress import COLORS, STYLE
from tacfind.report.version_figs import save

STORE = REPO / "runs" / "reports"
SPLITS = (("train", "training objects"), ("heldout", "zero-shot objects"))
FIGURES = {"objects": "probe_objects.webp", "confusion_train": "probe_confusion_train.webp",
           "confusion_heldout": "probe_confusion_heldout.webp", "ctime": "probe_ctime.webp"}


def feature_name(key: str) -> str:
    """Readable name of a probed feature key ("e_touch:v14" -> "e_touch v14")."""
    base, _, v = key.partition(":")
    return {"raw": "raw window summary", "e_touch_random": f"e_touch {v} arch., random weights"}.get(
        base, f"{base} {v}".strip())


def import_probe(src: Path, version: str, store: Path = STORE) -> Path:
    """Copy probe.json into the version's store (figures are redrawn by the report)."""
    dest = store / version / "probe"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy2(src / "probe.json", dest / "probe.json")
    return dest


def per_object(ax, s: dict, color: str, title: str) -> None:
    """Sorted per-object test accuracy of the split's best feature: linear head bars, k-NN (k = 20) dots."""
    t1 = s["t1"][s["best"]]
    lin, knn = np.array(t1["linear"]["per_class"], float), np.array(t1["knn"]["k20"]["per_class"], float)
    order = np.argsort(np.nan_to_num(lin, nan=-1))
    x = np.arange(len(order))
    ax.bar(x, lin[order], color=color, label=f"linear head ({feature_name(s['best'])})")
    ax.plot(x, knn[order], "o", color="#262626", ms=4, label="k-NN head, k = 20")
    ax.set_xticks(x, [s["objects"][i].replace("_", " ") for i in order], rotation=75, fontsize=7)
    chance(ax, s["chance"]["uniform"], f"chance 1/{len(order)}")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("test accuracy (top-1)")
    ax.set_title(title, fontsize=9.5)


def confusion(s: dict, label: str, path: Path) -> None:
    """Row-normalised confusion matrix of the best feature's linear head (rows = touched object)."""
    m = np.array(s["t1"][s["best"]]["linear"]["confusion"], float)
    m = m / np.maximum(m.sum(1, keepdims=True), 1)
    n, names = len(m), [o.replace("_", " ") for o in s["objects"]]
    size = 3.0 + 0.2 * n
    with plt.rc_context(STYLE | {"axes.grid": False}):
        fig, ax = plt.subplots(figsize=(size + 1.5, size))
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n), names, rotation=90, fontsize=7 if n > 20 else 8)
        ax.set_yticks(range(n), names, fontsize=7 if n > 20 else 8)
        ax.set_xlabel("predicted object")
        ax.set_ylabel("touched object")
        ax.set_title(f"{label}: linear head on {feature_name(s['best'])}, share of each touched object's test steps",
                     fontsize=9.5)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        fig.tight_layout()
        save(fig, path)


def contact_time(result: dict, path: Path) -> None:
    """Linear-head top-1 by contact time of a few features, one panel per split."""
    runs = sorted({k.split(":")[1] for k in result["train"]["t1"] if ":" in k})
    feats = ["z_touch", *[f"e_touch:{v}" for v in runs], "raw"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, (split, label) in zip(axes, SPLITS):
            s, x = result[split], np.arange(len(BINS))
            for i, f in enumerate(feats):
                ax.plot(x, [s["t1"][f]["linear"]["by_ctime"][b] for b in BINS], "-o", color=COLORS[i], lw=2, ms=5,
                        label=feature_name(f))
            chance(ax, s["chance"]["uniform"], f"chance 1/{len(s['objects'])}")
            ax.set_xticks(x, [f"contact {b}" for b in BINS])
            ax.set_ylim(0, 1)
            ax.set_ylabel("test top-1, linear head")
            ax.set_title(f"{label} ({len(s['objects'])}-way)", fontsize=9.5)
        axes[0].legend(loc="upper left", frameon=False, fontsize=8)
        fig.tight_layout()
        save(fig, path)


def probe_figures(result: dict, out: Path) -> dict[str, str]:
    """The four probe figures into `out`; returns {figure key: file name}."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.4, 1]})
        for ax, (split, label), color in zip(axes, SPLITS, COLORS):
            per_object(ax, result[split], color, f"{label}, worst first")
        axes[0].legend(loc="upper left", frameon=False, fontsize=8)
        fig.tight_layout()
        save(fig, out / FIGURES["objects"])
    for split, label in SPLITS:
        confusion(result[split], label.capitalize(), out / FIGURES[f"confusion_{split}"])
    contact_time(result, out / FIGURES["ctime"])
    return dict(FIGURES)


def split_rows(s: dict) -> dict:
    """Page data of one split: counts, chance, T1 and T2 rows per feature, best and worst objects, main confusions."""
    top = "top5" if len(s["objects"]) >= 20 else "top3"
    t1 = [{"feature": feature_name(f), "key": f, "linear": {k: r["linear"][k] for k in ("top1", top, "balanced")},
           "knn": {k: r["knn"][k]["top1"] for k in r["knn"]} | {top: r["knn"]["k20"][top],
                                                               "balanced": r["knn"]["k20"]["balanced"]},
           "wd": r["wd"]} for f, r in s["t1"].items()]
    t2 = [{"feature": feature_name(f), "key": f, "linear": r["linear"]["auroc"], "knn": r["knn"]["k20"]["auroc"],
           "wd": r["wd"]} for f, r in s["t2"].items()]
    best = s["t1"][s["best"]]["linear"]
    acc = {o: a for o, a in zip(s["objects"], best["per_class"]) if a == a}  # NaN: object absent from the test worlds
    ranked = sorted(acc, key=acc.get)
    m = np.array(best["confusion"], float)
    share = m / np.maximum(m.sum(1, keepdims=True), 1)  # of each touched object's test steps
    np.fill_diagonal(share, 0)
    pairs = [(s["objects"][i], s["objects"][j], float(share[i, j])) for i, j in
             zip(*np.unravel_index(np.argsort(-share, axis=None)[:5], share.shape))]
    keep = ("n", "n_test", "worlds", "test_worlds", "episodes", "chance", "target_share", "conf_head",
            "sanity_shuffled", "kept_before_cap", "windows", "iters")
    return {k: s[k] for k in keep if k in s} | {
        "classes": len(s["objects"]), "top": top, "best": feature_name(s["best"]), "t1": t1, "t2": t2,
        "counts": dict(zip(s["objects"], s["counts"])), "worst": [[o, acc[o]] for o in ranked[:5]],
        "bestObjects": [[o, acc[o]] for o in ranked[::-1][:5]], "confusions": pairs}


def probe_data(folder: Path, prefix: str) -> tuple[dict, dict[str, Path]] | None:
    """Page data and figures of a probe folder (None without probe.json); figures are drawn into `folder`.

    Returns:
        ({"label", "settings", "train", "heldout" (`split_rows`), "figures" {key: published path}},
         {published path: source file}).
    """
    path = folder / "probe.json"
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    names = probe_figures(result, folder)
    figs = {k: f"{prefix}/{n}" for k, n in names.items()}
    data = {"label": result.get("label", ""), "settings": result["settings"], "figures": figs}
    data |= {split: split_rows(result[split]) for split, _ in SPLITS}
    return data, {figs[k]: folder / n for k, n in names.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Copy probe results into the report store of a run version.")
    ap.add_argument("version", help="run version, e.g. v14")
    ap.add_argument("src", type=Path, help="output directory of scripts/evaluate.py --probe")
    args = ap.parse_args()
    print(f"copied into {import_probe(args.src, args.version)}; now run python scripts/report.py")
