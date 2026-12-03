"""Architecture figures of the v14 perception networks in the style of Vaswani et al. 2017, Fig. 1.

(A) target encoder, (B) cross-modal matcher (latent variant), (C) grouped vector attention. Every label follows
`tacfind/networks/{target_encoder,point_transformer,matcher}.py` with the resolved config of v14 (dim 128, depth 2,
stages 128/64, k 16, 8 groups, relation width 16, 8 latent touch tokens). Writes SVG + PNG per figure and one combined
PNG (A | B, C as a framed inset) to docs/figures/. Run: `python -m tacfind.viz.arch_figures`.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from tacfind.viz.arch_canvas import (ATTN, EMB, FFN, LIN, LOSS, MUTED, NORM, POOL, SOFT, Canvas)  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "docs" / "figures"
W = 2.9  # main box width, inch


def draw_target_encoder(c: Canvas) -> None:
    """(A) TargetEncoder (target_encoder.py) with one PointTransformerBlock and TransitionDown opened up."""
    c.text(0, 0.42, "Target point cloud", 10, weight="bold")
    c.text(0, 0.12, "(B, N = 512, 6) = [(xyz − centroid) / 0.1 m  ‖  unit normal]", 7.5, MUTED)
    emb = c.box(0, 1.25, W, 0.58, "Point Embedding", EMB, sub="Linear 6→128 · GELU · Linear 128→128",
                params="17,408")
    c.arrow((0, 0.62), emb.bot)
    c.container(-2.05, 1.95, 2.25, 7.2, "2×", where="right")
    c.text(2.37, 4.25, "stages\nm = 128, 64", 7.5, MUTED, ha="left", va="top")
    td = c.box(0, 2.72, W, 1.0, "Transition Down", FFN,
               sub="farthest point sampling → m centres p_c\nkNN group (k = 16), MLP on [p_j − p_c ‖ x_j]:\n"
                   "Linear 131→128 · LayerNorm · GELU · max over k", params="17,152\neach")
    c.arrow(emb.top, td.bot, label="(B, 512, 128)")
    c.container(-1.45, 3.62, 1.85, 6.82, "2×")
    c.text(-1.57, 4.95, "56,840\nper block", 7, MUTED, ha="right", va="top", style="italic")
    c.arrow(td.top, (0, 3.62), label="(B, m, 128), p (B, m, 3)", ly=0.0)
    x = 0
    ln = c.box(x, 4.1, 2.3, 0.36, "LayerNorm", NORM)
    lin_in = c.box(x, 4.65, 2.3, 0.36, "Linear 128→128", LIN)
    att = c.box(x, 5.35, 2.3, 0.62, "Vector Self-Attention", ATTN, size=9,
                sub="grouped (Fig. C), kNN k = 16 on p,\nG = 8, R = 16, positional terms")
    lin_out = c.box(x, 6.0, 2.3, 0.36, "Linear 128→128", LIN)
    add = c.box(x, 6.5, 2.3, 0.34, "Add", NORM)
    c.arrow((x, 3.62), ln.bot)
    c.arrow(ln.top, lin_in.bot)
    c.arrow(lin_in.top, att.bot)
    c.arrow(att.top, lin_out.bot)
    c.arrow(lin_out.top, add.bot)
    c.arrow((x, 3.8), (1.5, 3.8), (1.5, 6.5), add.side(1), head=True)
    c.arrow((-1.4, 5.35), att.side(-1), label="p", lx=-0.02, ly=0.08, lha="center")
    c.arrow(add.top, (x, 7.2), head=False)
    ln2 = c.box(0, 7.75, W, 0.36, "LayerNorm", NORM)
    c.arrow((0, 7.2), ln2.bot, label="(B, 64, 128)")
    c.arrow(ln2.top, (0, 8.25), head=False)
    c.arrow((0, 8.25), (1.25, 8.25))
    c.text(1.32, 8.25, "target tokens (B, M = 64, 128)\n+ positions (B, 64, 3), m\n→ matcher (Fig. B)", 8,
           ha="left", weight="bold")
    pool = c.box(0, 8.8, W, 0.36, "Max-pool over 64 tokens", POOL)
    c.arrow((0, 8.25), pool.bot)
    head = c.box(0, 9.5, W, 0.36, "Linear 128→128", LIN, params="16,768 with\nfinal LayerNorm")
    c.arrow(pool.top, head.bot, label="(B, 128)")
    c.arrow(head.top, (0, 10.05))
    c.text(0, 10.25, "z_target (B, 128)", 10, weight="bold")
    c.text(0, 10.55, "InfoNCE vs e_touch (cosine, τ = 0.1)  ·  uniformity (t = 2) over the library", 7.5, LOSS)
    c.caption(0, -0.2, "(A) Target encoder, as trained in v14 · 295,840 parameters")


def draw_matcher(c: Canvas) -> None:
    """(B) CrossModalMatcher with LatentTokenizer (matcher.py): `matcher.embed` left, `matcher.confidence` right."""
    xl, xr, w = -2.25, 1.85, 2.6
    c.container(-3.75, 0.75, -0.75, 5.05)
    c.text(-3.62, 4.8, "matcher.embed\n149,120 params", 8, weight="bold", ha="left")
    c.container(-0.1, 0.75, 4.05, 7.85)
    c.text(3.92, 7.6, "matcher.confidence\n90,249 params", 8, weight="bold", ha="right")
    c.text(xl, 0.38, "z_touch (B, 128)", 10, weight="bold")
    c.text(xl, 0.1, "frozen CNN-1D touch encoder (v12)", 7.5, MUTED)
    split = c.box(xl, 1.35, w, 0.6, "Linear 128 → 8·128", LIN, sub="split into 8 tokens · 132,096")
    c.arrow((xl, 0.55), split.bot)
    ln = c.box(xl, 2.05, w, 0.36, "LayerNorm", NORM)
    c.arrow(split.top, ln.bot, label="(B, 8, 128)")
    c.arrow(ln.top, (xl, 2.6), head=False)
    c.text(xl - 0.08, 2.6, "touch tokens", 7.5, MUTED, ha="right", style="italic")
    mean = c.box(xl, 3.2, w, 0.42, "Mean over 8 tokens", POOL, sub="masked mean, all valid")
    c.arrow((xl, 2.6), mean.bot)
    ln_h = c.box(xl, 3.82, w, 0.36, "LayerNorm", NORM)
    c.arrow(mean.top, ln_h.bot, label="(B, 128)")
    lin_h = c.box(xl, 4.32, w, 0.36, "Linear 128→128", LIN, size=9)
    c.arrow(ln_h.top, lin_h.bot)
    c.arrow(lin_h.top, (xl, 5.3))
    c.text(xl, 5.48, "e_touch (B, 128)", 10, weight="bold")
    c.text(xl, 5.78, "InfoNCE vs the library's z_target (Fig. A)\ncosine, τ = 0.1 (stage 1)", 7.5, LOSS)
    c.text(xr + 0.75, 0.38, "target tokens t (B, 64, 128)", 10, weight="bold")
    c.text(xr + 0.75, 0.1, "from Fig. A (positions unused)", 7.5, MUTED)
    ln_t = c.box(xr + 0.75, 1.3, 1.6, 0.36, "LayerNorm", NORM)
    c.arrow((xr + 0.75, 0.55), ln_t.bot)
    ln_k = c.box(xr - 1.05, 2.6, 1.3, 0.36, "LayerNorm", NORM)
    c.arrow((xl, 2.6), ln_k.side(-1), label="(B, 8, 128)", lx=0.55, ly=0.12, lha="center")
    att = c.box(xr, 3.55, 3.4, 0.72, "Vector Cross-Attention", ATTN,
                sub="grouped (Fig. C): G = 8, R = 16 · 23,560\nkeys = all 8 touch tokens, no positions")
    c.arrow(ln_k.top, att.at(-1.05 / 3.4, False), label="K, V", lx=0.06)
    c.arrow(ln_t.top, att.at(0.22, False), label="Q", lx=0.06)
    cat = c.box(xr - 0.3, 4.45, 2.8, 0.42, "Concat [t, e, t − e]", POOL)
    c.arrow((xr + 0.75, 2.0), (3.85, 2.0), (3.85, 4.45), cat.side(1))
    c.arrow(att.at(-0.3 / 3.4, True), cat.bot, label="explained e (B, 64, 128)", lx=0.08)
    mlp = c.box(xr - 0.3, 5.35, 3.4, 0.68, "Feed Forward (MLP)", FFN,
                sub="Linear 384→128 · LayerNorm · GELU\nLinear 128→128 · 66,048")
    c.arrow(cat.top, mlp.bot, label="(B, 64, 384)")
    mean_t = c.box(xr - 0.3, 6.2, 2.8, 0.36, "Mean over 64 tokens", POOL)
    c.arrow(mlp.top, mean_t.bot, label="(B, 64, 128)")
    c.arrow(mean_t.top, (xr - 0.3, 6.7), head=False)
    c.text(xr - 0.38, 6.62, "z_diff (B, 128)", 7.5, MUTED, ha="right", style="italic")
    lin_c = c.box(xr - 0.3, 7.15, 2.0, 0.36, "Linear 128→1", LIN, size=9)
    c.arrow((xr - 0.3, 6.7), lin_c.bot)
    c.arrow((xr - 0.3, 6.7), (4.35, 6.7))
    c.text(4.42, 6.7, "z_diff → actor", 9, ha="left", weight="bold")
    c.arrow(lin_c.top, (xr - 0.3, 8.1))
    sig = c.box(xr - 0.3, 8.35, 2.0, 0.36, "Sigmoid", SOFT)
    c.text(xr - 0.22, 7.98, "logit (B,)", 7.5, MUTED, style="italic", ha="left")
    c.arrow(sig.top, (xr - 0.3, 8.85))
    c.text(xr - 0.3, 9.02, "confidence b̂ (B,)  → actor", 10, weight="bold")
    c.text(xr - 0.3, 9.32, "BCE (on the logit) vs label b = target coverage in [0, 1] (stage 2)", 7.5, LOSS)
    c.text(4.42, 6.4, "actor inputs, detached;\nunused in v14 (policy is blind)", 7, MUTED, ha="left")
    c.caption(0.1, -0.2, "(B) Point-transformer matcher, latent variant, as trained in v14")


def draw_vector_attention(c: Canvas) -> None:
    """(C) VectorAttention (point_transformer.py); dashed = positional terms (absent in the v14 matcher)."""
    xq, xk, xp, xv, y1 = -1.6, 0.2, 2.0, 3.9, 0.92
    c.text(xq, -0.1, "queries x_q (B, Q, 128)", 8.5, weight="bold")
    c.text(xp, -0.1, "keys / values x_kv (B, N, 128)", 8.5, weight="bold")
    c.arrow((xp, 0.08), (xp, 0.3), head=False)
    c.arrow((xk, 0.3), (xv, 0.3), head=False)
    phi = c.box(xq, y1, 1.55, 0.44, "Linear φ", LIN, sub="128→16 · 2,064")
    psi = c.box(xk, y1, 1.55, 0.44, "Linear ψ", LIN, sub="128→16 · 2,064")
    alpha = c.box(xv, y1, 1.55, 0.44, "Linear α", LIN, sub="128→128 · 16,512")
    c.arrow((xq, 0.08), phi.bot)
    c.arrow((xk, 0.3), psi.bot)
    c.arrow((xv, 0.3), alpha.bot)
    c.text(xp, 0.72, "p_i − p_j (B, Q, K, 3)", 7.5, MUTED, style="italic")
    theta = c.box(xp, 1.4, 1.5, 0.44, "Linear θ · GELU", EMB, size=8.5, sub="3→16 · 64")
    c.arrow((xp, 0.84), theta.bot, dashed=True)
    minus = c.op(-0.7, 2.0, "−")
    c.arrow(phi.top, (xq, 2.0), minus.side(-1), label="(B, Q, 16)", lx=0.06)
    c.arrow(psi.top, (xk, 2.0), minus.side(1), label="gather K nbrs", lx=0.06)
    plus = c.op(-0.7, 2.65, "+")
    c.arrow(minus.top, plus.bot)
    c.text(-0.82, 2.33, "(B, Q, K, 16)", 7.5, MUTED, ha="right", style="italic")
    th_rel = c.box(0.75, 2.65, 1.3, 0.44, "Linear θ_rel", EMB, size=8.5, sub="16→16 · 272")
    c.arrow(theta.top, (xp, 2.65), th_rel.side(1), dashed=True, label="h_ij (B, Q, K, 16)", lx=0.06)
    c.arrow(th_rel.side(-1), plus.side(1), dashed=True)
    gamma = c.box(-0.7, 3.4, 2.2, 0.56, "MLP γ", FFN, sub="Linear 16→16 · GELU\nLinear 16→8 · 408")
    c.arrow(plus.top, gamma.bot)
    soft = c.box(-0.7, 4.3, 2.2, 0.5, "Softmax over neighbours j", SOFT, sub="masked keys → weight 0")
    c.arrow(gamma.top, soft.bot, label="(B, Q, K, 8)", lx=0.06)
    th_val = c.box(xp, 4.3, 1.5, 0.5, "Linear θ_val", EMB, size=8.5, sub="16→128 · 2,176")
    c.arrow((xp, 2.65), th_val.bot, dashed=True)
    grp = c.box(xv, 3.4, 1.55, 0.56, "Split groups", POOL, sub="8 groups × 16 ch")
    c.arrow(alpha.top, grp.bot, label="v (B, N, 128)", lx=0.06)
    wsum = c.box(1.6, 5.3, 5.4, 0.62, "Weighted sum per group", ATTN,
                 sub="y_i,g = Σ_j w_ij,g (v_j,g + δ_ij,g),  one weight per group of 16 ch")
    c.arrow(soft.top, wsum.at(-2.3 / 5.4, False), label="w", lx=0.06)
    c.arrow(th_val.top, wsum.at(0.4 / 5.4, False), dashed=True, label="δ_ij", lx=0.06)
    c.arrow(grp.top, wsum.at(2.3 / 5.4, False), label="(B, N, 8, 16)", lx=0.06)
    c.arrow(wsum.top, (1.6, 6.05), label="flatten groups", lx=0.06)
    c.text(1.6, 6.23, "y (B, Q, 128)", 10, weight="bold")
    c.text(1.6, -0.5, "dashed = positional terms: used in the target encoder's self-attention (kNN, k = 16);\n"
           "absent in the v14 matcher's cross-attention (no positions, all keys are neighbours)", 7.5, MUTED,
           va="top")
    c.caption(1.6, -1.05, "(C) Grouped vector attention, as trained in v14 · 23,560 parameters")


FIGURES = {  # name: (draw, (x0, x1, y0, y1) extent in inch)
    "v14_target_encoder": (draw_target_encoder, (-2.75, 3.75, -0.55, 10.8)),
    "v14_point_transformer": (draw_matcher, (-4.0, 6.0, -0.55, 9.55)),
    "v14_vector_attention": (draw_vector_attention, (-2.75, 5.05, -1.4, 6.45)),
}


def _axes(fig: plt.Figure, rect: tuple[float, float, float, float], ext: tuple[float, ...]) -> Canvas:
    ax = fig.add_axes(rect)
    c = Canvas(ax)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    return c


def render(out: Path = OUT, long_px: int = 2000) -> list[Path]:
    """Write each figure as SVG + PNG (long side ~long_px) and the combined PNG (A | B, framed C). Returns: paths."""
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (draw, ext) in FIGURES.items():
        w, h = ext[1] - ext[0], ext[3] - ext[2]
        fig = plt.figure(figsize=(w, h))
        draw(_axes(fig, (0, 0, 1, 1), ext))
        for suffix, dpi in ((".svg", 72), (".png", long_px / max(w, h))):
            fig.savefig(out / f"{name}{suffix}", dpi=dpi, facecolor="white")
            paths.append(out / f"{name}{suffix}")
        plt.close(fig)
    exts = [e for _, e in FIGURES.values()]
    widths, gap = [e[1] - e[0] for e in exts], 0.3
    W_tot, H_tot = sum(widths) + gap * 2, max(e[3] - e[2] for e in exts)
    fig, x = plt.figure(figsize=(W_tot, H_tot)), 0.0
    for (draw, ext), w in zip(FIGURES.values(), widths):
        h = ext[3] - ext[2]
        draw(_axes(fig, (x / W_tot, (H_tot - h) / H_tot, w / W_tot, h / H_tot), ext))
        if draw is draw_vector_attention:  # C is an inset: framed
            fig.patches.append(FancyBboxPatch(((x + 0.05) / W_tot, (H_tot - h + 0.05) / H_tot), (w - 0.1) / W_tot,
                                              (h - 0.1) / H_tot, boxstyle="round,pad=0,rounding_size=0.008",
                                              transform=fig.transFigure, fc="none", ec="#9a9a9a", lw=0.9))
        x += w + gap
    path = out / "v14_perception_architecture.png"
    fig.savefig(path, dpi=2 * long_px / W_tot, facecolor="white")
    plt.close(fig)
    return paths + [path]


if __name__ == "__main__":
    for p in render():
        print(p)
