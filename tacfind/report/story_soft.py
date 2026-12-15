"""Softness-check figures of the v24a story block (`tacfind.report.story`), drawn from the saved outputs of the
softness diagnostics (`tacfind.diagnostics.soft_decode`: dec_*.json; `tacfind.diagnostics.squeeze`: squeeze_*.json)
and the K5 / material tables: how well rigidity can be read from touch, what one slow finger press shows, how close
the simulated contact stiffness comes to its target, and how the new rigidity scale moved the parts. Laptop side, CPU.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from tacfind.report.story_run import BIG, REF, RUN  # noqa: E402
from tacfind.report.version_figs import save  # noqa: E402

CUES = (("tactile", "touch\nsensors"), ("proprio_no_tau", "joint\nangles"), ("proprio", "angles +\ntorque"),
        ("both", "touch +\nangles"))
COLLECTORS = (("dec_exp.json", "scripted explorer"), ("dec_pol.json", "v12 policy"))
# Single-finger slow press on a 0.2 kg block, cap on (diagnostic run of 2026-12-14/15, tacfind/diagnostics/
# finger_press.py; its output file was not kept, the numbers are those reported by that run).
PRESS = {"k5": (0.05, 0.1, 0.3, 1, 3, 10, 30, np.inf), "slope": (0.09, 0.25, 5.1, 7.4, 10.2, 12.6, 12.5, 13.0),
         "depth": (21.7, 22.5, 15.9, 6.5, 2.7, 1.3, 1.3, 0.09)}
RIGID_X = 100.0  # where "rigid" sits on the log K5 axis


def decode_rows(folder: Path) -> list[list]:
    """[collector, windows, objects (unseen), rigid share, accuracy per cue...] of the decodability runs (touches
    above the force split)."""
    rows = []
    for name, label in COLLECTORS:
        d = json.loads((folder / name).read_text())
        rows.append([label, d["windows"], d["test_objects"], d["classes"][-1] / sum(d["classes"]),
                     *[d["groups"][k]["above"] for k, _ in CUES]])
    return rows


def press_panels(slope_ax, depth_ax) -> None:
    """Torque slope and peak depth against K5 (log axis), the part where the slope is within 5 % of rigid shaded."""
    k5 = np.array([RIGID_X if np.isinf(k) else k for k in PRESS["k5"]])
    slope, depth = np.array(PRESS["slope"]), np.array(PRESS["depth"])
    alike = k5[np.argmax(slope >= 0.95 * slope[-1])]
    for ax, y, title, unit in ((slope_ax, slope, "finger torque rise", "N m per rad"),
                               (depth_ax, depth, "deepest press", "mm")):
        ax.axvspan(alike / 1.4, RIGID_X * 1.6, color="#d9d9d9", alpha=0.6, lw=0)
        ax.plot(k5, y, "o-", color=REF, lw=2.4, ms=8)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 1, 10, RIGID_X], ["0.1", "1", "10", "rigid"])
        ax.set_xlabel("object stiffness K5 (N/mm)")
        ax.set_title(title, loc="left")
        ax.set_ylabel(unit)
        ax.set_ylim(bottom=0)
    slope_ax.text(alike * 2.5, slope[-1] * 0.35, "torque cannot\ntell it from\nrigid", ha="center", fontsize=12)


def decode_figure(folder: Path, path: Path) -> list[list]:
    """Grouped bars of decodability (cue x collector) with the chance line, then the press panels; returns the rows
    of `decode_rows`."""
    rows = decode_rows(folder)
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": (1.5, 1, 1)})
        x = np.arange(len(CUES))
        for i, (row, color) in enumerate(zip(rows, (REF, RUN))):
            axes[0].bar(x + (i - 0.5) * 0.38, row[4:], 0.38, color=color, label=row[0])
        axes[0].axhline(0.2, color="#262626", ls="--", lw=1.6)
        axes[0].text(len(CUES) - 0.5, 0.21, "chance 0.20", ha="right", fontsize=12)
        axes[0].set_xticks(x, [c for _, c in CUES])
        axes[0].set_ylim(0, 0.5)
        axes[0].set_ylabel("balanced accuracy")
        axes[0].set_title("rigidity class read from a touch", loc="left")
        axes[0].legend(frameon=False, fontsize=12, loc="upper right")
        press_panels(axes[1], axes[2])
        fig.tight_layout()
        save(fig, path)
    return rows


def calibration(rec: list[dict], indenter: str = "tip") -> tuple[list[float], list[float], np.ndarray]:
    """(masses kg, target K5 N/mm, (M, K) simulated / target K5) of a squeeze record; NaN where the block is too
    light to show the target (target above its rigid ceiling and the reading below half of it)."""
    rec = [r for r in rec if r["indenter"] == indenter and np.isfinite(r["k5"])]
    masses, k5 = sorted({r["mass"] for r in rec}), sorted({r["k5"] for r in rec})
    out = np.full((len(masses), len(k5)), np.nan)
    for r in rec:
        if r["k5"] < r["rigid_ceiling_k5"] or r["k5_sim"] > 0.5 * r["k5"]:
            out[masses.index(r["mass"]), k5.index(r["k5"])] = r["k5_sim"] / r["k5"]
    return masses, k5, out


def moved_parts(n: int = 14) -> list[tuple[str, float, float]]:
    """(object / part, old modulus-based rigidity, new K5 rigidity) of the `n` parts whose rigidity moved most."""
    from tacfind.assets import materials
    from tacfind.assets.rigidity import load, rigidity
    from tacfind.envs.gso import labels
    repo = Path(__file__).resolve().parents[2]
    parts = yaml.safe_load((repo / "configs" / "objects" / "gso67_parts.yaml").read_text())["objects"]
    mats, (table, scale), name = materials.load(), load(), labels()
    out = []
    for obj, ps in table.items():
        for part, (k5, _, _) in ps.items():
            old = mats[parts[obj]["parts"][part]["material"]].rigidity[0]
            label = name[obj] if len(ps) == 1 else f"{name[obj]} ({part})"
            out.append((label, old, float(rigidity(k5, scale["soft"], scale["rigid"]))))
    return sorted(out, key=lambda t: -abs(t[2] - t[1]))[:n]


def table_figure(squeeze: Path, path: Path) -> None:
    """Calibration heat table (target K5 x block mass) and the dot plot of the parts that moved most on the new
    rigidity scale."""
    masses, k5, ratio = calibration(json.loads(squeeze.read_text()))
    moved = moved_parts()
    with plt.rc_context(BIG | {"axes.grid": False}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": (1.1, 1)})
        a.imshow(ratio, cmap="RdBu_r", norm=TwoSlopeNorm(1.0, 0.0, 2.0), aspect="auto")
        for (i, j), v in np.ndenumerate(ratio):
            a.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=13,
                   color="#262626" if np.isnan(v) or 0.6 < v < 1.5 else "white")
        a.set_xticks(range(len(k5)), [f"{k:g}" for k in k5])
        a.set_yticks(range(len(masses)), [f"{m * 1000:g} g" if m < 1 else f"{m:g} kg" for m in masses])
        a.set_xlabel("target stiffness K5 (N/mm)")
        a.set_ylabel("block mass")
        a.set_title("simulated / target stiffness (1.00 = exact)", loc="left")
        y = np.arange(len(moved))[::-1]
        for yi, (_, old, new) in zip(y, moved):
            b.plot([old, new], [yi, yi], color="#bfbfbf", lw=2, zorder=1)
        b.scatter([m[1] for m in moved], y, s=70, color="#8c8c8c", label="old (material modulus)", zorder=2)
        b.scatter([m[2] for m in moved], y, s=70, color=REF, label="new (fingertip stiffness K5)", zorder=3)
        b.set_yticks(y, [m[0] for m in moved], fontsize=11)
        b.set_xlim(-0.02, 1.02)
        b.set_xlabel("rigidity (0 = soft, 1 = rigid)")
        b.set_title("parts that moved most", loc="left")
        b.legend(frameon=False, fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2)
        b.grid(axis="x", color="#e0e0e0")
        fig.tight_layout()
        save(fig, path)
