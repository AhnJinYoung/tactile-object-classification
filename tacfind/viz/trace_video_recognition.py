""""How recognition is scored" layout of the trace video (`tacfind/viz/trace_video.py`), for the report page: per
frame the 4-view clip, a fixed settings panel in plain words, the top 5 of the split's library by cosine to the touch
code (best guess first; scene objects, the target and the touched object marked), the confidence with its label and
curve, and a status line with a running tally of the episode. 1280 x 720, dark like the clips.

Every number is read from the traced episode: `sim_lib` (int8, stated step), `top1` / `top1_lib` (best guesses from
the unquantised cosines), `touched`, `b_hat`, `b`; the run's overall scores come from its metrics (`ctx["scores"]`).
"""

import numpy as np
from PIL import Image, ImageDraw

from tacfind.viz.trace_video import clip_image, dashed, font, mix, name, paragraph, rgb, title_card

W, H, CRF = 1280, 720, 24
BG, PANEL, FG, MUTED, LINE = rgb("#12161c"), rgb("#1a2029"), rgb("#e6e9ef"), rgb("#9aa3b2"), rgb("#313a47")
BLUE, RED, GREEN, GOLD, SKY = rgb("#338ced"), rgb("#eb6263"), rgb("#00a888"), rgb("#e2b54c"), rgb("#6fb3e6")
GREY = rgb("#4a5260")
TITLES = {"A": "the hand lifts the target", "B": "the hand lifts a distractor", "C": "objects never seen in training"}
PX_PER_COS = 280  # bar length per unit of cosine
NEG_PX = 56  # room left of zero for negative cosines (clipped beyond)


def prepare(ep: dict) -> dict:
    """Adds the cosines to the library (`sim_lib` (S, n_lib): int8-decoded, scene objects exact), its ranking per
    step (`order` (S, n_lib), best first) and the running tally (`tally` (S, 3): scored steps, right among the scene,
    right among the library)."""
    lib = ep["library"]
    sim = ep["q"]["sim_lib"].copy()  # (S, n_lib)
    sim[:, [lib.index(o) for o in ep["objects"]]] = ep["sim"]  # scene objects: the exact cosines
    order = np.argsort(-sim, axis=1, kind="stable")
    for k, best in enumerate(ep["top1_lib"]):  # int8 near-ties: the exact best guess stays first
        if best is not None:
            j = lib.index(best)
            order[k] = [j] + [i for i in order[k] if i != j]
    hits = [(t is not None, t is not None and t == a, t is not None and t == b)
            for t, a, b in zip(ep["touched"], ep["top1"], ep["top1_lib"])]
    return ep | {"sim_lib": sim, "order": order, "tally": np.cumsum(np.array(hits, dtype=int), 0),
                 "split_word": "training" if ep["split"] == "train" else "zero-shot"}


def title(letter: str, ep: dict, ctx: dict) -> np.ndarray:
    """2 s card: what will happen in this scenario."""
    n = len(ep["library"])
    return title_card((W, H), BG, FG, MUTED, f"{letter}. {TITLES.get(letter, ep['kind']).capitalize()}", [
        f"Scene ({ep['split_word']} objects): {', '.join(name(o) for o in ep['objects'])}.",
        f"Target: {name(ep['target'])}. The hand lifts: {name(ep['lifted'])}.",
        f"Best guess = the most similar of the {n} {ep['split_word']} objects, scored while an object is touched."])


def settings(d: ImageDraw.ImageDraw, ep: dict, ctx: dict, box: tuple[int, int, int, int]) -> None:
    """The fixed panel: who acts, what is compared, candidates, rule, target, the run's overall scores."""
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, 8, fill=PANEL, outline=LINE)
    x, w = x0 + 14, x1 - x0 - 28
    y = paragraph(d, x, y0 + 10, "Settings of this evaluation", 17, FG, w, bold=True) + 4
    s, n, m = ctx["scores"], len(ep["library"]), len(ep["objects"])
    f2 = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
    items = [("Actor", f"the frozen blind policy {ctx['actor']} (mean action); it does not know the target."),
             ("Compared", "touch code e_touch of the last 1.5 s vs the shape code z_target of each candidate: cosine "
                          "similarity."),
             ("Candidates", f"the {n} {ep['split_word']} objects; {m} of them are in this scene (■); the target is "
                            f"★ {name(ep['target'])}."),
             ("Rule", "highest cosine = best guess. Scored only at steps with a touch in the last 1.5 s (touched = "
                      "the object with most contacts); right if best guess = touched object."),
             (f"Whole run {ctx['run']}", f"top-1 among the scene {f2(s['scene'])} train / {f2(s['sceneHeld'])} "
                                         f"zero-shot (chance {f2(s['chance'])}); among the library {f2(s['library'])} "
                                         f"/ {f2(s['libraryHeld'])}; confidence AUROC {f2(s['auroc'])} / "
                                         f"{f2(s['aurocHeld'])}.")]
    for head, text in items:
        d.text((x, y), head, font=font(14, True), fill=SKY)
        y = paragraph(d, x, y + 18, text, 14, FG, w, lead=1.25) + 4
    half_step = ep["q_scale"]["sim_lib"] / 2
    d.text((x, y1 - 22), f"All values recorded; cosines outside the scene ±{half_step:.3f}.",
           font=font(13), fill=MUTED)


def top5(d: ImageDraw.ImageDraw, ep: dict, k: int, box: tuple[int, int, int, int]) -> None:
    """Top 5 of the library by cosine at step k, best guess first; greyed while no step is scored."""
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, 8, fill=PANEL, outline=LINE)
    lib, sim, touched = ep["library"], ep["sim_lib"][k], ep["touched"][k]
    scored, n = touched is not None, len(lib)
    d.text((x0 + 14, y0 + 10), f"Top 5 of the {n} {ep['split_word']} objects by cosine similarity", font=font(17, True),
           fill=FG)
    d.text((x1 - 14, y0 + 12), "★ target   ■ in scene   ▢ touched", font=font(14), fill=MUTED, anchor="ra")
    zero, top = x0 + 410, y0 + 40
    d.line([(zero, top - 4), (zero, top + 5 * 32 - 4)], fill=LINE, width=1)
    for r, j in enumerate(ep["order"][k][:5]):
        y, obj, c = top + r * 32, lib[j], float(sim[j])
        fg, bar = (FG, BLUE) if scored else (GREY, GREY)
        if scored and obj == touched:
            d.rectangle((x0 + 8, y - 3, x1 - 8, y + 27), outline=FG, width=2)
        d.text((x0 + 22, y + 3), str(r + 1), font=font(17, True), fill=MUTED if scored else GREY)
        if obj == ep["target"]:
            d.text((x0 + 44, y + 1), "★", font=font(20), fill=GOLD if scored else GREY)
        if obj in ep["objects"]:
            d.text((x0 + 68, y + 3), "■", font=font(17), fill=SKY if scored else GREY)
        d.text((x0 + 92, y + 3), name(obj), font=font(17, r == 0), fill=fg)
        d.text((x0 + 362, y + 3), f"{c:.2f}", font=font(17), fill=fg, anchor="ra")
        length = max(-NEG_PX, min(c * PX_PER_COS, x1 - 150 - zero))
        if abs(length) >= 1:
            d.rectangle((min(zero, zero + length), y + 4, max(zero, zero + length), y + 22), fill=bar)
        if r == 0 and scored:
            right = obj == touched
            d.text((max(zero, zero + length) + 10, y + 4), "◀ best guess " + ("✓" if right else "✗"),
                   font=font(15, True), fill=GREEN if right else RED)
    if not scored:
        msg = "nothing touched in the last 1.5 s: not scored"
        f = font(18, True)
        cx, cy = (x0 + x1) / 2, top + 2.5 * 32 - 6
        d.rounded_rectangle((cx - f.getlength(msg) / 2 - 14, cy - 18, cx + f.getlength(msg) / 2 + 14, cy + 18), 6,
                            fill=BG, outline=LINE)
        d.text((cx, cy), msg, font=f, fill=FG, anchor="mm")
        return
    rank = int(np.nonzero(ep["order"][k] == lib.index(touched))[0][0]) + 1
    best = ep["top1"][k]
    right = best == touched
    d.text((x0 + 14, y1 - 48), f"Touched object: {name(touched)}, rank {rank} of {n} (cosine "
                               f"{sim[lib.index(touched)]:.2f}).", font=font(15), fill=FG)
    d.text((x0 + 14, y1 - 26), f"Among the {len(ep['objects'])} scene objects only: best guess {name(best)} "
                               f"{ep['sim'][k][ep['objects'].index(best)]:.2f} " + ("✓ right" if right else "✗ wrong"),
           font=font(15), fill=GREEN if right else RED)


def confidence(d: ImageDraw.ImageDraw, ep: dict, k: int, box: tuple[int, int, int, int]) -> None:
    """Confidence bar with the label marker, and the running curves (confidence solid, label dashed)."""
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, 8, fill=PANEL, outline=LINE)
    b_hat, b = ep["b_hat"], ep["b"]
    d.text((x0 + 14, y0 + 10), "Confidence that the touched object is the target", font=font(15, True), fill=FG)
    bx, by, bw = x0 + 14, y0 + 38, 330
    d.rectangle((bx, by, bx + bw, by + 20), fill=BG, outline=LINE)
    if b_hat[k] * bw >= 1:
        d.rectangle((bx, by, bx + b_hat[k] * bw, by + 20), fill=BLUE)
    dashed(d, [(bx + b[k] * bw, by - 5), (bx + b[k] * bw, by + 25)], RED, 3, 5, 3)
    d.text((bx, by + 30), f"confidence {b_hat[k]:.2f}", font=font(16, True), fill=BLUE)
    d.text((bx + 175, by + 30), f"label b {b[k]:.2f} (dashed)", font=font(16), fill=RED)
    cx0, cy0, cx1, cy1 = x0 + 450, y0 + 12, x1 - 14, y1 - 22
    X = lambda i: cx0 + i / max(ep["steps"] - 1, 1) * (cx1 - cx0)  # noqa: E731
    Y = lambda v: cy1 - v * (cy1 - cy0)  # noqa: E731
    for v in (0, 0.5, 1):
        d.line([(cx0, Y(v)), (cx1, Y(v))], fill=LINE)
        d.text((cx0 - 6, Y(v)), f"{v:g}", font=font(12), fill=MUTED, anchor="rm")
    d.text((cx0, cy1 + 4), "0 s", font=font(12), fill=MUTED)
    d.text((cx1, cy1 + 4), f"{ep['steps'] * ep['dt']:.1f} s", font=font(12), fill=MUTED, anchor="ra")
    if k:
        dashed(d, [(X(i), Y(v)) for i, v in enumerate(b[:k + 1])], RED, 2)
        d.line([(X(i), Y(v)) for i, v in enumerate(b_hat[:k + 1])], fill=BLUE, width=3)
    d.line([(X(k), cy0), (X(k), cy1)], fill=FG, width=1)


def frame(ep: dict, letter: str, k: int, ctx: dict) -> np.ndarray:
    """The composed frame of step k (H, W, 3) uint8."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((14, 8), f"{letter}. {TITLES.get(letter, ep['kind']).capitalize()}", font=font(19, True), fill=FG)
    d.text((W - 14, 10), f"{ctx['run']}: how recognition is scored · views: {', '.join(ep['views'])}",
           font=font(15), fill=MUTED, anchor="ra")
    im.paste(clip := clip_image(ep, k, W), (0, 36))
    y = 36 + clip.height + 8
    settings(d, ep, ctx, (12, y, 444, H - 54))
    top5(d, ep, k, (456, y, W - 12, y + 252))
    confidence(d, ep, k, (456, y + 260, W - 12, H - 54))
    touched, best = ep["touched"][k], ep["top1_lib"][k]
    n, scene_ok, lib_ok = ep["tally"][k]
    verdict = "" if touched is None else (" ✓" if best == touched else " ✗")
    d.rounded_rectangle((12, H - 46, W - 12, H - 8), 8, fill=PANEL, outline=LINE)
    d.text((26, H - 27), f"t {(k + 1) * ep['dt']:.2f} s", font=font(16, True), fill=FG, anchor="lm")
    d.text((130, H - 27), f"touched: {name(touched)}   best guess: {name(best) if touched else 'none'}{verdict}",
           font=font(16), fill=FG, anchor="lm")
    d.text((W - 26, H - 27), f"this episode: {n} scored steps; right among the scene {scene_ok}, among the "
                             f"library {lib_ok}", font=font(16), fill=MUTED, anchor="rm")
    return np.asarray(im)
