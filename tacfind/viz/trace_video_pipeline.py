"""Pipeline layout of the trace video (`tacfind/viz/trace_video.py`): the report block "How a touch becomes a
confidence" (`docs/report/src/trace.js`) as a 1920 x 1080 video for slides, where the interactive block cannot run
(the player's seek bar takes the scrubber's place). Per frame: the 4-view clip, the touched object and best guess,
the time, and the block's six stages with the page's titles, short captions and colour scales (fixed per episode,
theme colours of the page's light theme). Every value is read from the traced episode's JSON.
"""

import numpy as np
from PIL import Image, ImageDraw

from tacfind.report.trace import SCENARIOS
from tacfind.viz.trace_video import clip_image, dashed, font, name, paragraph, rgb, title_card

W, H, CRF = 1920, 1080, 22
BG, PANEL, FG, MUTED, LINE = rgb("#f7f8fa"), rgb("#ffffff"), rgb("#1b2230"), rgb("#5b6475"), rgb("#d6dbe4")
NEG, POS, SEQ, LABEL, PRED = rgb("#257de0"), rgb("#f47230"), rgb("#1d5f8c"), rgb("#ec4647"), rgb("#257de0")
TITLES = {letter: title for _, letter, title in SCENARIOS}
AZ, EL = 0.6, 0.45  # the page's default view of the target shape, rad
STAGES = (
    ("Fingertips", "Pad force of the five fingertips over the last {seconds:.1f} s: rows thumb to pinky, newest at the "
                   "right, blank = no contact."),
    ("Touch encoder", "A 1-D CNN turns the last {steps} observations into z_touch, 128 numbers (top); a linear layer "
                      "splits it into 8 touch tokens (rows)."),
    ("Target encoder", "The target's point cloud (512 points) is summarised into 64 target tokens at the circled "
                       "points."),
    ("Cross-attention", "Each target token attends over the 8 touch tokens (matrix). Shape: each token's share of "
                        "the confidence logit, minus the mean."),
    ("Difference features", "Features of [target token, explained, difference] averaged into z_diff, 128 numbers "
                            "(top); below: change since the previous step."),
    ("Confidence", "A linear head reads z_diff: the confidence that the touched object is the target. Dashed: the "
                   "label b."),
)
PW, GAP, TOP = 306, 12, 430  # panel width, gap, panel top (px)
GFX = 172  # graphics start below the panel top (title + caption above)


def prepare(ep: dict) -> dict:
    """Adds the page's fixed colour ranges: per-step deviation of the logit shares from their mean over the target
    tokens (`dev` (S, M), `dev_lim`), the change of z_diff since the previous step (`delta` (S, C), `delta_lim`) and
    the largest pad force (`force_max`, N)."""
    contrib, zd = ep["q"]["contrib"], ep["q"]["z_diff"]
    dev = contrib - contrib.mean(1, keepdims=True)
    delta = np.concatenate([np.zeros_like(zd[:1]), np.diff(zd, axis=0)])
    return ep | {"dev": dev, "dev_lim": float(np.abs(dev).max()) or 1.0, "delta": delta,
                 "delta_lim": float(np.abs(delta).max()) or 1.0,
                 "force_max": max(1.0, float(np.max(ep["pad_force"])))}


def lerp(c0: tuple, c1: tuple, t: np.ndarray) -> np.ndarray:
    """Colour per value of t in [0, 1] (clipped), (..., 3) uint8."""
    t = np.clip(t, 0, 1)[..., None]
    return np.round(np.array(c0) + (np.array(c1) - np.array(c0)) * t).astype(np.uint8)


def diverging(v: np.ndarray, lim: float) -> np.ndarray:
    """The page's diverging scale: negative to blue, 0 white, positive to orange (|v| / lim)."""
    return np.where((v < 0)[..., None], lerp(PANEL, NEG, -v / (lim or 1)), lerp(PANEL, POS, v / (lim or 1)))


def grid(im: Image.Image, d: ImageDraw.ImageDraw, colours: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Heat grid of (rows, cols, 3) colours stretched over box, framed."""
    x0, y0, x1, y1 = box
    im.paste(Image.fromarray(colours).resize((x1 - x0, y1 - y0), Image.NEAREST), (x0, y0))
    d.rectangle(box, outline=LINE)


def cloud(d: ImageDraw.ImageDraw, xyz: np.ndarray, colours: np.ndarray, box: tuple[int, int, int, int],
          centres: np.ndarray | None = None) -> None:
    """Points (n, 3) mm drawn as the page's rotated projection (far first), optional token centres circled."""
    x0, y0, x1, y1 = box
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, 0.46 * min(x1 - x0, y1 - y0) / (np.linalg.norm(xyz, axis=1).max() or 1)

    def project(p):
        ca, sa, ce, se = np.cos(AZ), np.sin(AZ), np.cos(EL), np.sin(EL)
        xr, yr = p[:, 0] * ca - p[:, 1] * sa, p[:, 0] * sa + p[:, 1] * ca
        return xr, -(p[:, 2] * ce - yr * se), yr * ce + p[:, 2] * se

    xr, yr, depth = project(xyz)
    for i in np.argsort(-depth):
        x, y = cx + xr[i] * s, cy + yr[i] * s
        d.ellipse((x - 3.2, y - 3.2, x + 3.2, y + 3.2), fill=tuple(int(c) for c in colours[i]))
    if centres is not None:
        for x, y in zip(*project(centres)[:2]):
            d.ellipse((cx + x * s - 5, cy + y * s - 5, cx + x * s + 5, cy + y * s + 5), outline=FG, width=2)


def title(letter: str, ep: dict, ctx: dict) -> np.ndarray:
    """2 s card: the scenario as the page introduces it."""
    sel = ep["selection"]
    lines = [f"Scene: {', '.join(name(o) for o in ep['objects'])}.",
             f"Target: {name(ep['target'])}; the hand lifts {name(ep['lifted'])}"
             + (f"; first pad contact at {ep['first_contact_s']:.2f} s." if ep["first_contact_s"] else "."),
             f"The episode whose confidence at the hold is closest to the median ({sel['median']:.2f}) of "
             f"{sel['n']} such lifts."]
    return title_card((W, H), BG, FG, MUTED, f"{letter}: {TITLES.get(letter, ep['kind'])}", lines, scale=1.5)


def stage_gfx(im: Image.Image, d: ImageDraw.ImageDraw, ep: dict, k: int, i: int, x: int, y: int) -> str:
    """Graphics of stage i (0-5) at (x, y) (top left, width PW - 24); returns its readout text."""
    q, w, f2 = ep["q"], PW - 24, lambda v: f"{v:.2f}"  # noqa: E731
    if i == 0:
        H_ = ep["history"]
        win = np.full((5, H_), np.nan)
        for j in range(H_):
            s = k - (H_ - 1) + j
            if s >= 0:
                win[:, j] = np.where(np.array(ep["pad_valid"][s]) > 0, ep["pad_force"][s], np.nan)
        cols = np.where(np.isnan(win)[..., None], np.array(PANEL, np.uint8),
                        lerp(PANEL, SEQ, np.nan_to_num(win) / ep["force_max"]))
        for r, p in enumerate("TIMRP"):
            d.text((x, y + 20 + r * 40), p, font=font(18, True), fill=MUTED, anchor="lm")
        grid(im, d, cols, (x + 22, y, x + w, y + 200))
        now = [f"{p} {ep['pad_force'][k][j]:.1f} N" for j, p in enumerate(ep["pads"]) if ep["pad_valid"][k][j]]
        return (f"Contact now: {', '.join(now)}." if now else "No pad contact now.") + \
            f" Colour 0 to {ep['force_max']:.1f} N."
    if i == 1:
        z, tok = q["z_touch"][k], q["tokens"][k]
        lz, lt = float(np.abs(q["z_touch"]).max()), float(np.abs(q["tokens"]).max())
        grid(im, d, diverging(z[None], lz), (x, y, x + w, y + 24))
        grid(im, d, diverging(tok, lt), (x, y + 40, x + w, y + 240))
        return f"‖z_touch‖ {np.linalg.norm(z):.2f}. Blue negative, orange positive; range ±{f2(lz)} / ±{f2(lt)}."
    cl = ep["cloud"]
    xyz, token = np.array(cl["xyz"], float), np.array(cl["token"])
    if i == 2:
        cloud(d, xyz, np.tile(MUTED, (len(xyz), 1)), (x, y, x + w, y + 300), np.array(cl["centres"], float))
        return f"{len(cl['centres'])} target tokens; the target is {name(ep['target'])}."
    if i == 3:
        row = ep["dev"][k]
        cloud(d, xyz, diverging(row[token], ep["dev_lim"]), (x, y, x + w, y + 220))
        att = q["attn"][k].T  # (T touch tokens, M target tokens)
        T = att.shape[0]
        grid(im, d, lerp(PANEL, SEQ, att / (2 / T)), (x, y + 230, x + w, y + 310))
        raw = q["contrib"][k]
        return (f"Largest weight {att.max():.3f} (uniform {1 / T:.3f}). Shares span {raw.max() - raw.min():.3f}; "
                f"shape ±{ep['dev_lim']:.3f}.")
    if i == 4:
        zd, dz, lz = q["z_diff"][k], ep["delta"][k], float(np.abs(q["z_diff"]).max())
        d.text((x, y), "z_diff", font=font(18), fill=MUTED)
        grid(im, d, diverging(zd[None], lz), (x, y + 28, x + w, y + 64))
        d.text((x, y + 90), "change since the previous step", font=font(18), fill=MUTED)
        grid(im, d, diverging(dz[None], ep["delta_lim"]), (x, y + 118, x + w, y + 154))
        change = f"{np.linalg.norm(dz):.2f}" if k else "n/a"
        return f"‖z_diff‖ {np.linalg.norm(zd):.2f}; ‖change‖ {change}. Range ±{f2(lz)} / ±{f2(ep['delta_lim'])}."
    b_hat, b = ep["b_hat"], ep["b"]
    d.rectangle((x, y, x + w, y + 26), fill=BG, outline=LINE)
    if b_hat[k] * w >= 1:
        d.rectangle((x, y, x + b_hat[k] * w, y + 26), fill=PRED)
    dashed(d, [(x + b[k] * w, y - 6), (x + b[k] * w, y + 32)], LABEL, 3, 6, 4)
    d.text((x, y + 36), f"confidence {b_hat[k]:.2f}", font=font(20, True), fill=PRED)
    d.text((x, y + 64), f"label b {b[k]:.2f}", font=font(20), fill=LABEL)
    cx0, cy0, cx1, cy1 = x + 40, y + 100, x + w, y + 270
    X = lambda j: cx0 + j / max(ep["steps"] - 1, 1) * (cx1 - cx0)  # noqa: E731
    Y = lambda v: cy1 - v * (cy1 - cy0)  # noqa: E731
    for v in (0, 0.5, 1):
        d.line([(cx0, Y(v)), (cx1, Y(v))], fill=LINE)
        d.text((cx0 - 6, Y(v)), f"{v:g}", font=font(18), fill=MUTED, anchor="rm")
    dashed(d, [(X(j), Y(v)) for j, v in enumerate(b)], LABEL, 2)
    d.line([(X(j), Y(v)) for j, v in enumerate(b_hat)], fill=PRED, width=3)
    d.line([(X(k), cy0), (X(k), cy1)], fill=FG, width=2)
    d.text((cx1, cy1 + 4), "time →", font=font(18), fill=MUTED, anchor="ra")
    sims = ", ".join(f"{name(o)} {v:.2f}" for o, v in zip(ep["objects"], ep["sim"][k]))
    return f"Cosine to each scene object: {sims}."


def frame(ep: dict, letter: str, k: int, ctx: dict) -> np.ndarray:
    """The composed frame of step k (H, W, 3) uint8."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    im.paste(clip := clip_image(ep, k, W), (0, 0))
    y = clip.height + 14
    best, seconds = ep["top1"][k], ep["history"] * ep["dt"]
    head = f"{letter}: {TITLES.get(letter, ep['kind'])}"
    d.text((16, y), head, font=font(24, True), fill=FG)
    d.text((56 + font(24, True).getlength(head), y), f"Touched: {name(ep['touched'][k])}, best guess: "
                     f"{name(best) if best else f'none (no contact in the last {seconds:.1f} s)'}.",
           font=font(24), fill=FG)
    d.text((W - 16, y), f"t {(k + 1) * ep['dt']:.2f} s / {ep['steps'] * ep['dt']:.2f} s · step {k + 1} of "
                        f"{ep['steps']}", font=font(24, True), fill=MUTED, anchor="ra")
    for i, (head, caption) in enumerate(STAGES):
        x0 = GAP + i * (PW + GAP)
        d.rounded_rectangle((x0, TOP, x0 + PW, H - GAP), 10, fill=PANEL, outline=LINE)
        caption = caption.format(seconds=seconds, steps=ep["history"])
        d.text((x0 + 12, TOP + 12), f"{i + 1}. {head}", font=font(22, True), fill=FG)
        paragraph(d, x0 + 12, TOP + 44, caption, 18, MUTED, PW - 24, lead=1.2)
        readout = stage_gfx(im, d, ep, k, i, x0 + 12, TOP + GFX)
        paragraph(d, x0 + 12, H - GAP - 150, readout, 18, FG, PW - 24, lead=1.25)
    return np.asarray(im)
