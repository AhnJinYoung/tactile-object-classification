"""Architecture figure of the v15 / v16 pair (target finding with and without perception), in the style of
Vaswani et al. 2017, Fig. 1.

Two identical panels, v15 (`+experiment=find_perception`, policy=sighted) and v16 (`+experiment=find_blind`,
policy=blind); only the path from the frozen matcher to the actor differs and is drawn in the accent colour. Below:
what both runs share and the evaluation of both. Every label follows `tacfind/networks/{model,policy}.py` and the
resolved configs (dim 128, history 30, o_t 192-D, policy hidden 256-256-128, 28-D action, 8 slots x 10 privileged
values). Writes docs/figures/v15_v16_difference.{svg,png}. Run: `python -m tacfind.viz.v15_v16_figure`.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from tacfind.viz.arch_canvas import (ATTN, EMB, FFN, INK, LIN, MUTED, NORM, SOFT, Canvas)  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "docs" / "figures"
ACC, GREY, FROZEN_EC = "#1f5fbf", "#9a9a9a", "#8a8a8a"
X_OBS, X_TOUCH, X_DIFF, X_CONF, X_TGT = -3.55, -1.85, 0.55, 2.15, 2.45
PANEL = (-4.45, 5.35, -0.65, 10.35)  # x0, x1, y0, y1 in inch
W_FIG = 2 * (PANEL[1] - PANEL[0])
# evaluation (mean action, training objects, 128 worlds x 32 episodes per condition): v15, v16
RESULTS = [("success (target held)", 0.67, 0.33), ("pick precision", 0.88, 0.34),
           ("correct rejection, target absent", 0.72, 0.04)]


def frozen(c: Canvas, x: float, y: float, w: float, h: float, label: str, fill: str, sub: str) -> None:
    """Frozen module: hatched, grey outline, snowflake in the corner."""
    c.box(x, y, w, h, label, fill, sub=sub, ec=FROZEN_EC, hatch="////")
    c.text(x + w / 2 - 0.14, y + h / 2 - 0.15, "❄", 9, "#5b7fa8")


def trained(c: Canvas, x: float, y: float, w: float, h: float, label: str, fill: str, sub: str = "", **kw) -> None:
    """Trained module (PPO): bold outline."""
    c.box(x, y, w, h, label, fill, sub=sub, lw=1.9, **kw)


def draw_shared(c: Canvas) -> dict[str, float]:
    """Everything outside the difference zone: identical, quiet, in both panels. Returns: the actor box size."""
    c.text(X_OBS, -0.12, "o_t (B, 192)", 8.5, weight="bold")
    c.text(X_OBS, -0.4, "proprioception + touch\n+ previous action, now", 7, MUTED, va="top")
    c.text(X_TOUCH, -0.12, "o_t−29 … o_t (B, 30, 192)", 8.5, weight="bold")
    c.text(X_TOUCH, -0.4, "history of the same signals", 7, MUTED, va="top")
    c.text(X_TGT, -0.12, "Target point cloud (B, 512, 6)", 8.5, weight="bold")
    c.text(X_TGT, -0.4, "xyz + unit normal of the object to find", 7, MUTED, va="top")
    frozen(c, X_TOUCH, 1.15, 2.1, 0.62, "Touch encoder", EMB, "CNN-1D over 30 steps · v12")
    frozen(c, X_TGT, 1.15, 2.5, 0.62, "Target encoder", EMB, "point transformer · v14")
    c.arrow((X_TOUCH, 0.05), (X_TOUCH, 0.84))
    c.arrow((X_TGT, 0.05), (X_TGT, 0.84))
    frozen(c, 1.3, 3.05, 3.3, 0.78, "Matcher", ATTN, "cross-attention: 64 target tokens\nover 8 tokens of z_touch · v14")
    c.arrow((X_TGT, 1.46), (X_TGT, 2.66), label="64 target tokens (B, 64, 128)", lx=0.06)
    c.arrow((X_TOUCH, 1.46), (X_TOUCH, 2.15), (0.2, 2.15), (0.2, 2.66), label="z_touch (B, 128)", lx=0.06, ly=0.05)
    trained(c, X_TOUCH, 5.05, 1.55, 0.36, "LayerNorm", NORM)
    c.arrow((X_TOUCH, 2.15), (X_TOUCH, 4.87))
    c.arrow((X_TOUCH, 5.23), (X_TOUCH, 6.33))
    c.arrow((X_OBS, 0.05), (X_OBS, 6.33), label="o_t (B, 192)", lx=0.06, ly=1.2)
    c.box(-0.6, 6.6, 7.2, 0.54, "", "#f4f4f4")
    actor = dict(w=4.0, h=0.62)
    c.arrow((-0.6, 6.87), (-0.6, 7.6 - actor["h"] / 2))
    c.arrow((2.0, 6.87), (2.0, 7.0), (3.05, 7.0), (3.05, 7.29))
    c.arrow((4.0, 5.95), (4.0, 7.29))
    c.text(3.65, 5.62, "privileged state (B, 80)\ncritic only: object poses,\nis-target flag", 7, MUTED, ha="left",
           style="italic")
    trained(c, -0.6, 8.35 + 0.05, 3.4, 0.36, "Gaussian, learned log σ ≥ −1", SOFT, size=8.5)
    c.arrow((-0.6, 7.91), (-0.6, 8.22))
    c.arrow((-0.6, 8.58), (-0.6, 9.0))
    c.text(-0.6, 9.18, "action a_t (B, 28)", 10, weight="bold")
    c.text(-0.6, 9.45, "joint targets: arm 6 + hand 22", 7, MUTED)
    c.arrow((3.45, 7.91), (3.45, 9.0))
    c.text(3.45, 9.18, "value V (B,)", 10, weight="bold")
    return actor


def draw_panel(c: Canvas, sighted: bool) -> None:
    """One panel: v15 (sighted) or v16 (blind)."""
    actor = draw_shared(c)
    n_in = 449 if sighted else 320
    shape = "449 → 256 → 256 → 128 → 28" if sighted else "320 → 256 → 256 → 128 → 28"
    trained(c, -0.6, 7.6, actor["w"], actor["h"], "Actor MLP", FFN, sub=f"{shape}\nv12 weights"
            + (" + zero columns for LN(z_diff), b̂" if sighted else ""), size=9.5)
    trained(c, 3.45, 7.6, 1.9, 0.62, "Critic MLP", FFN, sub=f"{n_in} + 80 → … → 1\nv12 weights")
    c.text(-0.75, 6.66, "Concat:", 9.5, ha="right")
    c.text(-0.65, 6.66, f"{n_in}-D actor input", 9.5, ACC if sighted else INK, ha="left", weight="bold")
    zone = (-0.45, 3.65, 3.55, 6.22)
    c.ax.add_patch(FancyBboxPatch((zone[0], zone[1]), zone[2] - zone[0], zone[3] - zone[1],
                                  boxstyle="round,pad=0,rounding_size=0.15", fc="#eef3fb" if sighted else "#f7f7f7",
                                  ec=ACC, lw=1.2, ls=(0, (4, 2)), zorder=0.5))
    c.text(zone[0] - 0.1, 4.1, "the only\ndifference", 9, ACC, ha="right", weight="bold")
    if sighted:
        trained(c, X_DIFF, 5.05, 1.55, 0.36, "LayerNorm", NORM, ec=ACC, color=ACC)
        c.arrow((X_DIFF, 3.44), (X_DIFF, 4.87), color=ACC, lw=2.2, lcolor=ACC,
                label="z_diff (B, 128)\ndetached", lx=0.08, ly=0.05)
        c.arrow((X_DIFF, 5.23), (X_DIFF, 6.33), color=ACC, lw=2.2)
        c.arrow((X_CONF, 3.44), (X_CONF, 6.33), color=ACC, lw=2.2, lcolor=ACC,
                label="confidence b̂ (B, 1)\ndetached, raw", lx=0.08, ly=0.25)
        for x in (X_DIFF, X_CONF):
            c.ax.add_patch(Rectangle((x - 0.32, 6.34), 0.64, 0.12, fc=ACC, ec="none", zorder=4))
        return
    for x in (X_DIFF, X_CONF):  # the matcher's outputs stop here; logged, never read by the actor
        c.arrow((x, 3.44), (x, 4.05), color=GREY, head=False)
        c.text(x, 4.14, "✕", 11, "#b03a2e")
    c.text(X_DIFF - 0.08, 3.9, "z_diff", 7.5, GREY, ha="right", style="italic")
    c.text(X_CONF - 0.08, 3.9, "b̂", 7.5, GREY, ha="right", style="italic")
    c.arrow((2.95, 3.05), (3.5, 3.05), color=GREY, dashed=True, lw=0.8)
    c.text(3.58, 3.05, "logged only\n(confidence metrics)", 7.5, GREY, ha="left", style="italic")
    c.box(1.35, 5.0, 2.6, 0.5, "zeros", "white", sub="z_diff ← 0,  b̂ ← 0", ec=GREY, ls="--", color=GREY)
    for x in (X_DIFF, X_CONF):
        c.arrow((x, 5.25), (x, 6.33), color=GREY, dashed=True, lw=0.8)
        c.ax.add_patch(Rectangle((x - 0.32, 6.34), 0.64, 0.12, fc="white", ec=GREY, lw=0.6, ls="--", zorder=4))
    c.text(1.35, 5.9, "blind policy: no input columns", 7, GREY, style="italic")


def draw_legend(ax: plt.Axes) -> None:
    """Frozen / trained / read by the actor / zeros, in one row."""
    c, x = Canvas(ax), W_FIG / 2 - 7.2
    ax.set_xlim(0, W_FIG)
    ax.set_ylim(0, 0.5)
    frozen(c, x, 0.25, 0.9, 0.36, "", EMB, "")
    c.text(x + 0.6, 0.25, "frozen (weights of v12 / v14)", 9, ha="left")
    trained(c, x + 4.4, 0.25, 0.9, 0.36, "", FFN)
    c.text(x + 5.0, 0.25, "trained with PPO", 9, ha="left")
    c.arrow((x + 7.5, 0.25), (x + 8.5, 0.25), color=ACC, lw=2.2)
    c.text(x + 8.65, 0.25, "read by the actor (detached)", 9, ha="left")
    c.arrow((x + 11.5, 0.25), (x + 12.5, 0.25), color=GREY, dashed=True, lw=0.8)
    c.text(x + 12.65, 0.25, "zeros / logged only", 9, ha="left")


def draw_strips(ax: plt.Axes) -> None:
    """'Same in both' strip and the results strip (v15 bold, v16 plain)."""
    c, xm = Canvas(ax), W_FIG / 2
    ax.set_xlim(0, W_FIG)
    ax.set_ylim(0, 2.2)
    c.box(xm, 1.72, W_FIG - 0.4, 0.8, "", "#f6f6f6", ec=GREY)
    c.text(0.45, 1.72, "Same in both", 10, weight="bold", ha="left")
    c.text(2.5, 1.72, "Start: the v14 checkpoint (v12's actor and touch encoder, v14's target encoder and matcher).  "
           "Frozen: touch encoder, target encoder, matcher.\nTrained: actor, critic, log σ, LayerNorms (PPO, "
           "lr 3e-4).  Reward: target held +10, distractor held −5 (ends the episode), −0.02 per step carrying a "
           "distractor,\ngrab / lift shaping on the target only.  Scenes: 3–8 YCB objects, one the target.  "
           "20 s episodes.  300 M env steps.", 8.5, ha="left")
    c.box(xm, 0.62, W_FIG - 0.4, 1.1, "", "white", ec=GREY)
    c.text(0.45, 0.78, "Evaluation", 10, weight="bold", ha="left")
    c.text(0.45, 0.42, "mean action, training objects,\n4,096 episodes per condition", 7.5, MUTED, ha="left")
    for i, (name, a, b) in enumerate(RESULTS):
        x0 = 3.4 + i * 5.4
        c.text(x0, 0.98, name, 9, ha="left")
        for j, (tag, v, col, wt) in enumerate((("v15", a, ACC, "bold"), ("v16", b, GREY, "normal"))):
            y = 0.62 - j * 0.32
            c.text(x0, y, tag, 8.5, col, ha="left", weight=wt)
            ax.add_patch(Rectangle((x0 + 0.5, y - 0.1), 3.5 * v, 0.2, fc=col, ec="none", zorder=3))
            c.text(x0 + 0.6 + 3.5 * v, y, f"{v:.2f}", 9.5 if wt == "bold" else 9, col, ha="left", weight=wt)


def render(out: Path = OUT, px: int = 2400) -> list[Path]:
    """Write v15_v16_difference.{svg,png} (PNG ~px wide). Returns: the paths."""
    out.mkdir(parents=True, exist_ok=True)
    pw, ph = PANEL[1] - PANEL[0], PANEL[3] - PANEL[2]
    gap, legend_h, strip_h, title_h = 0.0, 0.5, 2.2, 0.75
    W, H = W_FIG, ph + legend_h + strip_h + title_h
    fig = plt.figure(figsize=(W, H))
    fig.text(0.5, 1 - 0.3 / H, "v15 vs v16: target finding with and without the matcher's output", ha="center",
             va="center", size=13, weight="bold", family="DejaVu Sans")
    for k, (sighted, title, cfg) in enumerate(((True, "v15: with perception", "+experiment=find_perception  "
                                                "(policy = sighted)"),
                                               (False, "v16: blind control", "+experiment=find_blind  "
                                                "(policy = blind)"))):
        ax = fig.add_axes((k * (pw + gap) / W, (legend_h + strip_h) / H, pw / W, ph / H))
        c = Canvas(ax)
        ax.set_xlim(PANEL[0], PANEL[1])
        ax.set_ylim(PANEL[2], PANEL[3])
        c.text(0.15, 10.12, title, 12, ACC if sighted else INK, weight="bold")
        c.text(0.15, 9.82, cfg, 8, MUTED)
        draw_panel(c, sighted)
    fig.add_artist(plt.Line2D([0.5, 0.5], [(legend_h + strip_h + 0.2) / H, 1 - 0.55 / H], color="#cccccc", lw=0.8))
    draw_legend(fig.add_axes((0, strip_h / H, 1, legend_h / H)))
    draw_strips(fig.add_axes((0, 0, 1, strip_h / H)))
    paths = [out / "v15_v16_difference.svg", out / "v15_v16_difference.png"]
    fig.savefig(paths[0], facecolor="white")
    fig.savefig(paths[1], dpi=px / W, facecolor="white")
    plt.close(fig)
    return paths


if __name__ == "__main__":
    for p in render():
        print(p)
