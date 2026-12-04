"""Drawing primitives for architecture figures in the style of Vaswani et al. 2017, Fig. 1.

Used by `tacfind/viz/arch_figures.py`. Coordinates are in inches on a matplotlib axes (1 unit = 1 inch), so font
sizes stay consistent when several figures are composed into one image.
"""

from dataclasses import dataclass

from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

# Pastel fills of the paper's Fig. 1.
ATTN, FFN, NORM, EMB = "#fbdcb0", "#c5e4f3", "#f3f2c0", "#f7d0d2"
LIN, SOFT, POOL, CONT = "#dcd3ec", "#cfe8cb", "#e4e4e4", "#f2f2f2"
INK, MUTED, LOSS = "#222222", "#6a6a6a", "#9b2d20"
FONT = "DejaVu Sans"


@dataclass
class Box:
    """Placed element: centre (x, y), width w and height h in inches."""

    x: float
    y: float
    w: float
    h: float

    @property
    def top(self) -> tuple[float, float]:
        return self.x, self.y + self.h / 2

    @property
    def bot(self) -> tuple[float, float]:
        return self.x, self.y - self.h / 2

    def side(self, dx: float, dy: float = 0.0) -> tuple[float, float]:
        """Point on the left (dx < 0) or right (dx > 0) edge, offset dy from the centre."""
        return self.x + (self.w / 2 if dx > 0 else -self.w / 2), self.y + dy

    def at(self, fx: float, top: bool) -> tuple[float, float]:
        """Point on the top / bottom edge at fraction fx of the width from the centre (-0.5 .. 0.5)."""
        return self.x + fx * self.w, self.y + (self.h / 2 if top else -self.h / 2)


class Canvas:
    """Thin wrapper over an Axes with the figure idiom: boxes, adders, arrows, containers, notes."""

    def __init__(self, ax: Axes):
        self.ax = ax
        ax.set_aspect("equal")
        ax.axis("off")

    def text(self, x: float, y: float, s: str, size: float = 9, color: str = INK, ha: str = "center",
             va: str = "center", **kw) -> None:
        self.ax.text(x, y, s, size=size, color=color, ha=ha, va=va, family=FONT, zorder=6, linespacing=1.25, **kw)

    def box(self, x: float, y: float, w: float, h: float, label: str, fill: str, size: float = 9.5,
            sub: str = "", params: str = "", bold: bool = False, ec: str = INK, lw: float = 0.9, ls: str = "-",
            hatch: str = "", color: str = INK) -> Box:
        """Rounded box with a main label and an optional smaller second line; parameter count to its right.
        `hatch` (e.g. "////", drawn in light grey) marks frozen modules; ec / lw / ls style the outline."""
        shape = dict(boxstyle="round,pad=0,rounding_size=0.09", zorder=3)
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, fc=fill, ec=ec, lw=lw, ls=ls, **shape))
        if hatch:  # hatch takes the edge colour: a second, outline-free patch keeps the outline's colour free
            self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, fc="none", ec="#d2d2d2", lw=0,
                                             hatch=hatch, **shape))
        if sub:  # stack the label (size pt) and the n-line sub text (size - 2 pt) around the centre
            n, lab_h, line = 1 + sub.count("\n"), size / 60, (size - 2) * 1.25 / 72
            total = lab_h + 0.05 + n * line
            self.text(x, y + total / 2 - lab_h / 2, label, size, color, weight="bold" if bold else "normal")
            self.text(x, y - total / 2 + n * line / 2, sub, size - 2, MUTED)
        else:
            self.text(x, y, label, size, color, weight="bold" if bold else "normal")
        if params:
            self.text(x + w / 2 + 0.08, y, params, 7, MUTED, ha="left", style="italic")
        return Box(x, y, w, h)

    def op(self, x: float, y: float, sym: str, r: float = 0.14) -> Box:
        """Circled operator (+, -, x, ||)."""
        self.ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=0.9, zorder=3))
        self.text(x, y + 0.005, sym, 10)
        return Box(x, y, 2 * r, 2 * r)

    def container(self, x0: float, y0: float, x1: float, y1: float, label: str = "", where: str = "left",
                  fill: str = CONT) -> None:
        """Rounded grey container around a repeated block; `label` (e.g. "2x") beside it."""
        self.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.18",
                                         fc=fill, ec="#8a8a8a", lw=0.9, zorder=1))
        if label:
            x = x0 - 0.12 if where == "left" else x1 + 0.12
            self.text(x, (y0 + y1) / 2, label, 11, ha="right" if where == "left" else "left", weight="bold")

    def arrow(self, *pts: tuple[float, float], label: str = "", lx: float = 0.08, ly: float = 0.0,
              dashed: bool = False, head: bool = True, lha: str = "left", color: str = INK,
              lw: float = 1.0, lcolor: str = MUTED) -> None:
        """Polyline through pts with an arrow head at the end; a shape label beside the first segment."""
        label_seg = pts[:2]
        if dashed and head:  # dashed shaft, solid head: the head is a separate last 0.1-inch segment
            (xa, ya), (xb, yb) = pts[-2], pts[-1]
            d = max(((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5, 1e-9)
            pts = (*pts[:-1], (xb - 0.1 * (xb - xa) / d, yb - 0.1 * (yb - ya) / d), (xb, yb))
        ls = (0, (3, 2)) if dashed else "-"
        for a, b in zip(pts[:-2], pts[1:-1]):
            self.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=2, solid_capstyle="butt")
        style = f"-|>,head_length={4.5 * lw ** 0.5},head_width={2.4 * lw ** 0.5}" if head else "-"
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle=style, color=color, lw=lw,
                                          ls="-" if head else ls, shrinkA=0, shrinkB=0, zorder=2, mutation_scale=1))
        if label:
            (xa, ya), (xb, yb) = label_seg
            self.text((xa + xb) / 2 + lx, (ya + yb) / 2 + ly, label, 7.5, lcolor, ha=lha, style="italic")

    def caption(self, x: float, y: float, s: str) -> None:
        self.text(x, y, s, 10.5, va="top")
