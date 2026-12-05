"""Live panels of the target-finding evaluation clips (`tacfind/viz/find_clips.py`): one 1280 x 720 frame per stored
display state, the three camera views on top and below them what the networks computed at that moment: the
confidence over time (carries shaded, lift / release / pick marked), the top 5 of the split's library by cosine of the
touch embedding e_touch to each object's shape code z_target, the scene objects against the (possibly absent) target,
and a state strip with the hold timer and z_diff; for a scene-set actor (v18) also each scene object's confidence b_k
and the target's scene statistics (p_target, margin). Settings and, at the end, the outcome are badges in the header.

Input: the episode dict of `find_clips.episode` (numpy series, one row per frame). Colours: Okabe-Ito (colour-blind
safe), always with a text label.
"""

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw

from tacfind.viz.trace_video import font, name, rgb

W, H, GAP, HEAD = 1280, 720, 8, 40
BG, PANEL, FG, MUTED, LINE, GREY = (rgb(c) for c in ("#12161c", "#1a2029", "#e6e9ef", "#9aa3b2", "#313a47",
                                                     "#5a6270"))
GREEN, RED, AMBER, SKY, YELLOW, PURPLE, BLUE = (rgb(c) for c in ("#009e73", "#d55e00", "#e69f00", "#56b4e9",
                                                                 "#f0e442", "#cc79a7", "#0072b2"))
DIVERGE = colormaps["PuOr"]


def ink(colour: tuple) -> tuple:
    """Black or white text, whichever reads on `colour` (luma)."""
    return (0, 0, 0) if 0.299 * colour[0] + 0.587 * colour[1] + 0.114 * colour[2] > 140 else (255, 255, 255)


def badge(d: ImageDraw.ImageDraw, x: float, y: float, text: str, colour: tuple, size: int = 15) -> float:
    """Filled rounded label at (x, y) top left; returns the x right of it."""
    f = font(size, True)
    w = f.getlength(text) + 16
    d.rounded_rectangle((x, y, x + w, y + size + 10), 6, fill=colour)
    d.text((x + 8, y + 5), text, font=f, fill=ink(colour))
    return x + w + 8


def header(d: ImageDraw.ImageDraw, ep: dict, k: int) -> None:
    """Settings badges; the outcome badge once the episode is over."""
    x = badge(d, GAP, 8, f"{ep['version']} {ep['actor']}", BLUE, 14)
    x = badge(d, x, 8, f"{ep['split_word']} objects ({ep['n_lib']})", LINE, 14)
    x = badge(d, x, 8, f"target on the table: {name(ep['target_name'])}" if ep["present"] else
              f"target NOT on the table: {name(ep['target_name'])}", GREEN if ep["present"] else PURPLE, 14)
    if k >= ep["steps"] - 1:  # short texts here; the banner over the views has the long ones
        x = badge(d, x, 8, ep["end_short"], ep["end"][1], 14)
        if ep["no_pick"]:
            badge(d, x, 8, ep["contact_note"].replace(" at ", " "), LINE, 14)
    else:
        d.text((W - GAP, 14), f"t {ep['t'][k]:4.1f} s of {ep['t_end']:.1f} s", font=font(16, True), fill=FG,
               anchor="ra")


def panel(d: ImageDraw.ImageDraw, box: tuple, title: str, note: str = "") -> None:
    """Panel background with its title (and a muted note at the right)."""
    d.rounded_rectangle(box, 8, fill=PANEL, outline=LINE)
    d.text((box[0] + 12, box[1] + 7), title, font=font(15, True), fill=FG)
    if note:
        d.text((box[2] - 12, box[1] + 9), note, font=font(13), fill=MUTED, anchor="ra")


def chart(d: ImageDraw.ImageDraw, ep: dict, k: int, box: tuple, values: np.ndarray, lo: float, hi: float,
          colour: tuple, spans: bool = False, ticks: tuple = ()) -> tuple:
    """Line over the whole episode up to frame k (time axis 0..t_end s), the cursor, the carry spans; returns X, Y."""
    x0, y0, x1, y1 = box
    X = lambda i: x0 + ep["t"][i] / max(ep["t_end"], 1e-6) * (x1 - x0)  # noqa: E731
    Y = lambda v: y1 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (y1 - y0)  # noqa: E731
    if spans:
        for a, b, is_t in ep["spans"]:
            if a <= k:
                d.rectangle((X(a), y0, X(min(b, k)), y1), fill=(0, 70, 52) if is_t else (90, 40, 10))
    for v in ticks:
        d.line([(x0, Y(v)), (x1, Y(v))], fill=LINE)
        d.text((x0 - 5, Y(v)), f"{v:g}", font=font(12), fill=MUTED, anchor="rm")
    if k:
        d.line([(X(i), Y(v)) for i, v in enumerate(values[:k + 1])], fill=colour, width=2)
    d.line([(X(k), y0), (X(k), y1)], fill=FG, width=1)
    return X, Y


def confidence(d: ImageDraw.ImageDraw, ep: dict, k: int, box: tuple) -> None:
    """Confidence curve with carries shaded by what is held and the lift / release / pick events."""
    panel(d, box, "Confidence: the touched object is the target", ep["blind_note"])
    x0, y0, x1, y1 = box
    d.text((x0 + 14, y0 + 34), f"{ep['conf'][k]:.2f}", font=font(36, True), fill=SKY)
    d.text((x0 + 14, y0 + 80), "confidence\nnow", font=font(13), fill=MUTED)
    if "rel" in ep:  # scene-set actor: the target against the other candidates
        p_t, margin = ep["rel"][k, :2]
        d.text((x1 - 12, y0 + 9), f"p_target {p_t:.2f}   margin {margin:+.2f}", font=font(13, True), fill=YELLOW,
               anchor="ra")
    d.rectangle((x0 + 14, y1 - 52, x0 + 26, y1 - 40), fill=(0, 70, 52))
    d.text((x0 + 32, y1 - 54), "held: target", font=font(12), fill=MUTED)
    d.rectangle((x0 + 14, y1 - 34, x0 + 26, y1 - 22), fill=(90, 40, 10))
    d.text((x0 + 32, y1 - 36), "held: not target", font=font(12), fill=MUTED)
    X, Y = chart(d, ep, k, (x0 + 150, y0 + 34, x1 - 14, y1 - 26), ep["conf"], 0, 1, SKY, True, (0, 0.5, 1))
    d.text((x0 + 150, y1 - 22), "0 s", font=font(12), fill=MUTED)
    d.text((x1 - 14, y1 - 22), f"{ep['t_end']:.1f} s", font=font(12), fill=MUTED, anchor="ra")
    last = {}  # x of the last labelled event per row: a close neighbour gets its mark only
    for i, kind in ep["events"]:
        if i <= k:
            colour = {"lift": FG, "release": AMBER, "pick": GREEN if ep["outcome"] == 0 else RED}[kind]
            mark = {"lift": "▲", "release": "▼", "pick": "★"}[kind]
            row = "low" if kind == "release" else "high"  # releases low, so they do not cover the lift labels
            x = min(X(i), x1 - 40)
            text = mark if x - last.get(row, -1e9) < 60 else f"{mark}{kind}"
            last[row] = x if text != mark else last[row]
            d.text((x, y1 - 44 if row == "low" else y0 + 30), text, font=font(12, True), fill=colour, anchor="ma")


def top5(d: ImageDraw.ImageDraw, ep: dict, k: int, box: tuple) -> None:
    """Top 5 of the library by cosine to e_touch at the last contact frame (greyed while nothing is touched)."""
    x0, y0, x1, y1 = box
    src, n = ep["src"][k], ep["n_lib"]
    panel(d, box, f"Top 5 of {n} by cos(e_touch, z)",
          f"{'★ target' if ep['present'] else '☆ absent target'}   ■ in scene   ▢ touched")
    if src < 0:
        d.text(((x0 + x1) / 2, (y0 + y1) / 2), "no contact yet", font=font(17, True), fill=MUTED, anchor="mm")
        return
    live = src == k
    cos, order, touched = ep["cos"][src], ep["order"][src], ep["touched"][src]
    fg, bar = (FG, SKY) if live else (GREY, GREY)
    zero, top = x0 + 330, y0 + 32
    for r, j in enumerate(order[:5]):
        y, lib = top + r * 23, ep["lib"][j]
        if lib == touched:
            d.rectangle((x0 + 8, y - 2, x1 - 8, y + 20), outline=YELLOW if live else GREY, width=2)
        if lib == ep["target"]:
            d.text((x0 + 16, y), "★" if ep["present"] else "☆", font=font(16), fill=GREEN if live else GREY)
        if lib in ep["scene"]:
            d.text((x0 + 36, y + 1), "■", font=font(15), fill=AMBER if live else GREY)
        d.text((x0 + 56, y + 1), f"{r + 1}. {name(ep['names'][lib])}", font=font(15, r == 0), fill=fg)
        d.text((zero - 8, y + 1), f"{cos[j]:+.2f}", font=font(15), fill=fg, anchor="ra")
        length = np.clip(cos[j], -0.15, 1.0) * (x1 - 20 - zero)
        d.rectangle((min(zero, zero + length), y + 3, max(zero, zero + length), y + 17), fill=bar)
    rank = lambda lib: int(np.flatnonzero(order == ep["lib"].index(lib))[0]) + 1  # noqa: E731
    jt = ep["lib"].index(ep["target"])
    word = "target" if ep["present"] else "absent target"
    d.text((x0 + 14, y1 - 44), ("touched object: " if live else "last touched (no contact now): ") +
           f"{name(ep['names'].get(int(touched)))}, rank {rank(touched)} of {n} (cos "
           f"{cos[ep['lib'].index(touched)]:+.2f})", font=font(14), fill=fg)
    d.text((x0 + 14, y1 - 24), f"{word} {name(ep['target_name'])}: rank {rank(ep['target'])} of {n} (cos "
                               f"{cos[jt]:+.2f})",
           font=font(14, True), fill=(GREEN if ep["present"] else PURPLE) if live else GREY)


def scene(d: ImageDraw.ImageDraw, ep: dict, k: int, box: tuple) -> None:
    """One row per scene object: touched yet, lifts so far, live cosine of e_touch to the target code while it is
    touched (last value held), and the shape-code cosine to the target (z_object . z_target)."""
    x0, y0, x1, y1 = box
    word = "target" if ep["present"] else "absent target"
    panel(d, box, f"Scene objects vs the {word} {name(ep['target_name'])}")
    b = ep.get("b_scene")  # scene-set actor: (S, K) each scene object's confidence b_k
    cols = (x0 + 14, x0 + 222, x0 + 290, x0 + 340, x0 + 455, x0 + 556) if b is None else (
        x0 + 14, x0 + 190, x0 + 250, x0 + 295, x0 + 385, x0 + 556, x0 + 485)
    heads = ("object", "touched", "lifts", "cos e_touch·z_t", "cos z_obj·z_t", "now") if b is None else (
        "object", "touched", "lifts", "cos e·z_t", "cos z·z_t", "now", "b_k now")
    for x, text in zip(cols, heads):
        d.text((x, y0 + 30), text, font=font(12, True), fill=MUTED)
    best = int(np.argmax(ep["shape_scene"]))
    for r, lib in enumerate(ep["scene"]):
        y, f = y0 + 50 + r * 19, font(14)
        now = ep["touched"][k] == lib
        if now:
            d.rectangle((x0 + 8, y - 1, x1 - 8, y + 17), outline=YELLOW, width=1)
        is_t = ep["present"] and lib == ep["target"]
        d.text((cols[0], y), ("★ " if is_t else "") + name(ep["names"][lib]), font=f, fill=GREEN if is_t else FG)
        d.text((cols[1] + 20, y), "✓" if ep["seen"][k, r] else "–", font=f, fill=FG if ep["seen"][k, r] else GREY)
        d.text((cols[2] + 12, y), str(int(ep["lifts"][k, r])), font=f, fill=FG)
        c = ep["touch_cos"][k, r]
        d.text((cols[3] + 24, y), "–" if np.isnan(c) else f"{c:+.2f}", font=f, fill=FG if now else MUTED)
        d.text((cols[4] + 12, y), f"{ep['shape_scene'][r]:+.2f}" + (" max" if r == best else ""), font=f, fill=FG)
        if b is not None:
            d.text((cols[6] + 8, y), "–" if np.isnan(b[k, r]) else f"{b[k, r]:.2f}", font=f, fill=FG if now else MUTED)
        status = "carried" if ep["up"][k, r] else "touching" if now else ""
        d.text((cols[5], y), status, font=font(13, True), fill=AMBER if ep["up"][k, r] else YELLOW)


def state(d: ImageDraw.ImageDraw, ep: dict, k: int, box: tuple) -> None:
    """Time, contact, carried object, hold timer to the pick; z_diff now as a strip and its norm over time."""
    x0, y0, x1, y1 = box
    panel(d, box, "State", ep["blind_note"])
    contact, carried = ep["touched"][k] >= 0, ep["carried_obj"][k]
    y = y0 + 32
    d.text((x0 + 14, y), f"t {ep['t'][k]:4.1f} s", font=font(15, True), fill=FG)
    d.ellipse((x0 + 100, y + 3, x0 + 112, y + 15), fill=YELLOW if contact else GREY)
    d.text((x0 + 118, y), f"contact: {'yes' if contact else 'no'}", font=font(15), fill=FG)
    d.text((x0 + 250, y), f"carried: {name(ep['names'][carried]) if carried >= 0 else '-'}", font=font(15), fill=FG)
    y += 26
    hold, full = ep["hold"][k], ep["hold_time"]
    d.text((x0 + 14, y), f"hold {hold:.1f} / {full:.1f} s to a pick", font=font(14), fill=FG)
    bx = x0 + 200
    d.rectangle((bx, y + 2, x1 - 14, y + 16), outline=LINE)
    if hold > 0:
        d.rectangle((bx, y + 2, bx + min(hold / full, 1) * (x1 - 14 - bx), y + 16), fill=AMBER)
    y += 26
    d.text((x0 + 14, y), f"z_diff now ({ep['zdiff'].shape[1]}-d; purple < 0 < orange)", font=font(13), fill=MUTED)
    y += 18
    z, cw = ep["zdiff"][k] / ep["z_scale"], (x1 - x0 - 28) / ep["zdiff"].shape[1]
    for i, v in enumerate(z):
        c = tuple(int(255 * u) for u in DIVERGE(0.5 + 0.5 * float(np.clip(v, -1, 1)))[:3])
        d.rectangle((x0 + 14 + i * cw, y, x0 + 14 + (i + 1) * cw, y + 16), fill=c)
    y += 22
    d.text((x0 + 14, y + 4), "|z_diff|", font=font(13), fill=MUTED)
    norm = ep["znorm"]
    chart(d, ep, k, (x0 + 80, y, x1 - 14, y1 - 8), norm, 0, float(norm.max()) or 1.0, PURPLE)


def frame(ep: dict, k: int, tiles: list[np.ndarray]) -> np.ndarray:
    """Frame k (H, W, 3) uint8: header, the camera tiles, the four panels; end banner over the views at the end."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    header(d, ep, k)
    x = GAP
    for t in tiles:
        im.paste(Image.fromarray(t), (x, HEAD + 4))
        x += t.shape[1] + GAP
    top = HEAD + 4 + tiles[0].shape[0] + GAP
    half = W // 2
    confidence(d, ep, k, (GAP, top, half - 4, top + 172))
    state(d, ep, k, (GAP, top + 180, half - 4, H - GAP))
    top5(d, ep, k, (half + 4, top, W - GAP, top + 186))
    scene(d, ep, k, (half + 4, top + 194, W - GAP, H - GAP))
    if k >= ep["steps"] - 1:
        text, colour = ep["end"]
        f = font(26, True)
        lines = [(text, colour)] + ([(ep["contact_note"], LINE)] if ep["no_pick"] else [])
        y = HEAD + 4 + tiles[0].shape[0] - 46 * len(lines) - 8
        for line, colour in lines:
            w = f.getlength(line)
            d.rounded_rectangle((W / 2 - w / 2 - 14, y, W / 2 + w / 2 + 14, y + 40), 8, fill=colour)
            d.text((W / 2, y + 20), line, font=f, fill=ink(colour), anchor="mm")
            y += 46
    return np.asarray(im)
