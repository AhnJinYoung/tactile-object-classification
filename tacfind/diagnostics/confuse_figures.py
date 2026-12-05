"""Figures of the confusability and operating-point analysis (`confuse_report.py`; matplotlib, PNG):

matrices_<split>.png (felt-shape distance, shape-code cosine, touch-probe confusion, confidence; one object order from
an average-linkage clustering of the felt-shape distance), error_vs_distance.png, error_split.png,
confidence_distributions.png, operating_point.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from tacfind.diagnostics import confuse_errors as ce  # noqa: E402
from tacfind.diagnostics.confuse_pairs import linkage_order  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]  # fixed categorical order
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"])
SPLIT_NAMES = {"train": "training objects", "heldout": "zero-shot objects"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 10, "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False})


def _matrix(ax, m: np.ndarray, names: list[str], order: np.ndarray, title: str, vmin: float, vmax: float, fig,
            cmap=SEQ, label: str = "") -> None:
    im = ax.imshow(m[np.ix_(order, order)], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ticks = [names[i] for i in order]
    ax.set_xticks(range(len(ticks)), ticks, rotation=90, fontsize=5 if len(ticks) > 20 else 7)
    ax.set_yticks(range(len(ticks)), ticks, fontsize=5 if len(ticks) > 20 else 7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).set_label(label, color=INK2)


def matrices(sd: dict, split: str, out: Path) -> None:
    """Four pair matrices of one split, rows = target Y, columns = other object X, in one clustering order."""
    order = linkage_order(sd["felt_aligned"])
    fig, axs = plt.subplots(2, 2, figsize=(15, 14) if len(order) > 20 else (11, 10))
    probe = ce.probe_confuse(sd)
    conf = ce.pair_value(sd, "conf_mean_grasp")
    _matrix(axs[0, 0], sd["felt_aligned"], sd["names"], order, "Felt shape: aligned Chamfer distance", 0,
            30, fig, SEQ.reversed(), "mm (dark = similar)")
    _matrix(axs[0, 1], sd["latent_cos"], sd["names"], order, "Shape code: cosine of z_target", -0.2, 1, fig,
            label="cosine")
    _matrix(axs[1, 0], probe, sd["names"], order, "Touch probe: pairwise confusion (best head, per window)", 0,
            0.5, fig, label="share of windows (0.5 = chance)")
    _matrix(axs[1, 1], conf, sd["names"], order, "Confidence holding X (column) for target Y (row), grasps", 0,
            max(0.3, float(np.nanmax(conf))), fig, label="mean confidence")
    fig.suptitle(f"v15, {SPLIT_NAMES[split]}: how different the objects are (rows = target, same order everywhere)",
                 color=INK)
    fig.tight_layout()
    fig.savefig(out / f"matrices_{split}.png", dpi=110)
    plt.close(fig)


def error_vs_distance(data: dict, res: dict, out: Path, min_exposed: int = 20) -> None:
    """Per-pair error rate (wrong + false picks / exposures) against five pair quantities, both splits."""
    keys = ["felt_aligned", "latent_cos", "probe_confuse", "conf_mean_grasp", "d_extent_mid"]
    fig, axs = plt.subplots(1, len(keys), figsize=(18, 3.8), sharey=True)
    for c, (split, sd) in enumerate(data.items()):
        picks = sd["picks_present"] + sd["picks_absent"]
        exposed = sd["exposed_present"] + sd["exposed_absent"]
        ok = ~np.eye(len(picks), dtype=bool) & (exposed >= min_exposed)
        for ax, k in zip(axs, keys):
            ax.scatter(ce.pair_value(sd, k)[ok], picks[ok] / exposed[ok], s=8 + exposed[ok] / 8, alpha=0.45,
                       color=SERIES[c], edgecolors="white", linewidths=0.3, label=SPLIT_NAMES[split])
    for ax, k in zip(axs, keys):
        rho = " / ".join(f"{res[s]['error_vs_distance'][k]['spearman']:.2f}" for s in data)
        ax.set_title(f"Spearman {rho} (training / zero-shot)", fontsize=8)
        ax.set_xlabel(ce.DISTANCES[k])
        ax.grid(color=GRID, lw=0.6)
    axs[0].set_ylabel("error rate of the pair (X picked when Y is the target)")
    axs[0].legend(frameon=False)
    fig.suptitle("v15: pair error rate vs pair distance (one dot per (target, other) pair, size = exposures)",
                 color=INK)
    fig.tight_layout()
    fig.savefig(out / "error_vs_distance.png", dpi=110)
    plt.close(fig)


def error_split(res: dict, out: Path) -> None:
    """Three-way split of the wrong / false picks per split and condition, and its sensitivity to the thresholds."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    labels, names = [], ["(i) same felt shape", "(ii) separable, confused by matcher / actor", "(iii) touch confuses"]
    bottoms = np.zeros(4)
    for c, cls in enumerate(("i", "ii", "iii")):
        vals = [res[s]["errors"][cond][cls] for s in ("train", "heldout") for cond in ("present", "absent")]
        axs[0].bar(range(4), vals, bottom=bottoms, color=SERIES[c], edgecolor="white", linewidth=2, label=names[c])
        bottoms += vals
    labels = [f"{SPLIT_NAMES[s]}\n{'wrong picks' if cond == 'present' else 'false picks'}"
              for s in ("train", "heldout") for cond in ("present", "absent")]
    axs[0].set_xticks(range(4), labels)
    axs[0].set_ylabel("episodes (of 4096 per condition)")
    axs[0].legend(frameon=False, fontsize=8)
    axs[0].set_title(f"Errors by class (felt shape < {res['settings']['delta_mm']:g} mm; probe confusion "
                     f"<= {res['settings']['probe_ok']:g})")
    for c, s in enumerate(("train", "heldout")):
        sens = res[s]["error_sensitivity"]
        for ls, p in zip(("-", "--", ":"), (0.05, 0.1, 0.2)):
            xs, ys = [], []
            for key, v in sens.items():
                d, pk = key.split("mm_")
                if float(pk) == p:
                    tot = sum(v[cond][k] for cond in ("present", "absent") for k in ("i", "ii", "iii"))
                    xs.append(float(d))
                    ys.append(sum(v[cond]["ii"] for cond in ("present", "absent")) / max(tot, 1))
            axs[1].plot(xs, ys, ls, color=SERIES[c], lw=2, marker="o", ms=4,
                        label=f"{SPLIT_NAMES[s]}, probe <= {p:g}")
    axs[1].set_xlabel("felt-shape threshold delta (mm)")
    axs[1].set_ylabel("share of errors in class (ii)")
    axs[1].set_ylim(0, 1)
    axs[1].grid(color=GRID, lw=0.6)
    axs[1].legend(frameon=False, fontsize=7)
    axs[1].set_title("Sensitivity of the class-(ii) share")
    fig.tight_layout()
    fig.savefig(out / "error_split.png", dpi=110)
    plt.close(fig)


def _ecdf(ax, x: np.ndarray, color: str, label: str, ls: str = "-") -> None:
    x = np.sort(x)
    if len(x):
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, lw=2, ls=ls,
                label=f"{label} (n={len(x)}, median {np.median(x):.2f})")


def confidence_distributions(data: dict, groups: dict, res: dict, out: Path) -> None:
    """ECDFs of the confidence statistics per carry group and split, and the reliability diagrams."""
    stats = [("conf0", "at the lift"), ("conf1", "1 s into the hold"), ("conf_max", "max over the hold")]
    fig, axs = plt.subplots(2, 4, figsize=(19, 8))
    for r, split in enumerate(data):
        for c, (s, title) in enumerate(stats):
            ax = axs[r, c]
            for k, (g, v) in enumerate(groups[split].items()):
                _ecdf(ax, v[s], SERIES[k], g, ":" if "released" in g else "-")
            ax.set_title(f"{SPLIT_NAMES[split]}: confidence {title}")
            ax.set_xlabel("confidence")
            ax.set_ylabel("share of carries <= x")
            ax.grid(color=GRID, lw=0.6)
            ax.legend(frameon=False, fontsize=6.5, loc="lower right")
        rel = res[split]["gate"]["reliability"]
        ax = axs[r, 3]
        ok = np.array(rel["n"]) >= 20
        ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=1)
        ax.plot(np.array(rel["mean_conf"])[ok], np.array(rel["p_target"])[ok], "-o", color=SERIES[0], lw=2, ms=5)
        for x, y, n in zip(np.array(rel["mean_conf"])[ok], np.array(rel["p_target"])[ok], np.array(rel["n"])[ok]):
            ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(4, -10), fontsize=6, color=INK2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("max confidence over the carry (bin mean)")
        ax.set_ylabel("P(held object is the target)")
        ax.set_title(f"{SPLIT_NAMES[split]}: reliability (carries per bin)")
        ax.grid(color=GRID, lw=0.6)
    fig.suptitle("v15 holds by what was held and what happened (solid: kept to the pick, dotted: released); "
                 "present and absent scenes pooled", color=INK)
    fig.tight_layout()
    fig.savefig(out / "confidence_distributions.png", dpi=110)
    plt.close(fig)


def operating_point(res: dict, out: Path) -> None:
    """F1, success and accuracy of the offline pick gate vs tau (pessimistic solid, optimistic dashed), and the
    closed-loop gate runs as points."""
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    taus = np.linspace(0, 1, 101)
    for ax, split in zip(axs, ("train", "heldout")):
        sw = res[split]["gate"]["sweeps"]
        for c, (metric, name) in enumerate((("f1", "F1"), ("success", "success (target picked)"),
                                            ("accuracy", "accuracy"))):
            for stat, ls in (("conf_end", "-"), ("conf_max", "--")):
                ax.plot(taus, sw[stat]["pessimistic"]["curve"][metric], ls, color=SERIES[c], lw=2,
                        label=f"{name}, gate on {'conf at pick' if stat == 'conf_end' else 'max over hold'}")
            ax.plot(taus, sw["conf_end"]["optimistic"]["curve"][metric], ":", color=SERIES[c], lw=1.5)
        cl = res[split]["gate"].get("closed_loop")
        if cl:
            for tau, row in cl["taus"].items():
                det = row["pooled"]
                for c, v in enumerate((det["f1"], det["recall"], det["accuracy"])):
                    ax.plot(float(tau), v, "o", color=SERIES[c], ms=8, mec="white", mew=2)
        ax.axhline(0.9, color="#c2c2c2", lw=1)
        ax.text(0.69, 0.905, "goal 0.9", ha="right", color=INK2, fontsize=8)
        ax.set_xlim(0, 0.7)
        ax.set_ylim(0, 1)
        ax.set_xlabel("gate threshold tau on the confidence")
        ax.set_title(f"{SPLIT_NAMES[split]} (dotted: optimistic counterfactual; dots: closed-loop runs)")
        ax.grid(color=GRID, lw=0.6)
    axs[0].set_ylabel("episode-level metric (present + absent pooled)")
    axs[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("v15 pick gate: a hold counts as a pick only if the confidence >= tau", color=INK)
    fig.tight_layout()
    fig.savefig(out / "operating_point.png", dpi=110)
    plt.close(fig)


RULES = (("no gate", "conf_end", "max_success"), ("confidence gate, best F1", "conf_end", "max_f1"),
         ("scene argmax", "scene_argmax", "at_half"), ("scene margin, best F1", "scene_margin", "max_f1"),
         ("catalogue argmax", "catalogue_argmax", "at_half"))


def scene_rules(res: dict, out: Path) -> None:
    """Episode-level metrics of the pick rules that know the other objects' clouds (pessimistic: a rejected pick ends
    the episode without a pick), on all scenes and on the scenes with a look-alike of the target."""
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.2), sharey=True)
    metrics = (("success", "success"), ("pick_precision", "pick precision"), ("f1", "F1"), ("accuracy", "accuracy"))
    for ax, (split, tag) in zip(axs, [(s, t) for s in ("train", "heldout") for t in ("all", "lookalike")]):
        sc = res[split]["gate"]["scene"]
        for r, (name, stat, point) in enumerate(RULES):
            m = sc[stat][tag]
            row = m["at_half"]["pessimistic"] if point == "at_half" else m["pessimistic"][point]
            vals = [row[k] for k, _ in metrics]
            ax.bar(np.arange(4) + (r - 2) * 0.16, vals, 0.16, color=SERIES[r], edgecolor="white", linewidth=1,
                   label=name)
        ax.set_xticks(range(4), [n for _, n in metrics])
        ax.set_title(f"{SPLIT_NAMES[split]}, {'all scenes' if tag == 'all' else 'scenes with a look-alike'}")
        ax.axhline(0.9, color="#c2c2c2", lw=1)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axs[0].set_ylim(0, 1)
    axs[0].set_ylabel("episode-level metric (present + absent)")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=5, loc="upper center",
               bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("v15 picks re-decided with the clouds of the other objects known (frozen matcher run once per "
                 "candidate; a rejected pick counts as no pick)", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "scene_rules.png", dpi=110)
    plt.close(fig)


def figures(res: dict, data: dict, out: Path) -> None:
    """Every figure of the analysis into `out`."""
    from tacfind.diagnostics.gate_report import carry_groups
    for split, sd in data.items():
        matrices(sd, split, out)
    error_vs_distance(data, res, out)
    if all("scene" in res[s]["gate"] for s in data):
        scene_rules(res, out)
    error_split(res, out)
    confidence_distributions(data, {s: carry_groups(sd["rec"]) for s, sd in data.items()}, res, out)
    operating_point(res, out)
