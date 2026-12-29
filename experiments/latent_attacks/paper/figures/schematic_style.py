"""Colours and drawing helpers shared by the schematic figures (Figures 1, 2, 3 and 6)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[3] / "figures"
INK, INK2, INK3, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3de", "#ffffff"
CODE, GM, RAND, REST = "#2a78d6", "#eb6834", "#1baf7a", "#c9c8c3"
BAD, GOOD, PANEL, PANEL_BAD, PANEL_CODE = "#c62828", "#1b8a5a", "#f6f5f1", "#fbefee", "#eef4fc"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "text.color": INK, "figure.facecolor": SURF,
                     "savefig.facecolor": SURF})


def rbox(ax, x, y, w, h, fc, ec="none", lw=0.8, r=0.6, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, p, q, color=INK2, lw=1.0, ms=8, z=6, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def robot(ax, x, y, s, happy):
    """Robot head and body; happy = blue face with a smile, else red eyes and a frown."""
    face, eye = ("#dfe9f6", INK) if happy else ("#f6dede", BAD)
    ax.plot([x, x], [y + 2.6 * s, y + 3.8 * s], color=INK2, lw=0.9, zorder=3)
    ax.add_patch(Circle((x, y + 4.0 * s), 0.45 * s, fc=CODE if happy else BAD, ec="none", zorder=3))
    rbox(ax, x - 3.4 * s, y - 2.6 * s, 6.8 * s, 5.2 * s, fc=face, ec=INK2, lw=0.9, r=1.1 * s, z=2)
    for dx in (-1.4, 1.4):
        ax.add_patch(Circle((x + dx * s, y + 0.6 * s), 0.7 * s, fc=eye, ec="none", zorder=3))
    if happy:
        ax.add_patch(Arc((x, y - 0.9 * s), 2.8 * s, 1.6 * s, theta1=200, theta2=340, color=INK, lw=1.1, zorder=3))
    else:
        ax.add_patch(Arc((x, y - 1.9 * s), 2.8 * s, 1.6 * s, theta1=20, theta2=160, color=INK, lw=1.1, zorder=3))
    rbox(ax, x - 2.6 * s, y - 6.4 * s, 5.2 * s, 3.4 * s, fc=face, ec=INK2, lw=0.9, r=0.8 * s, z=2)


def hacker(ax, x, y, s):
    ax.add_patch(Polygon([(x - 3.6 * s, y - 5.0 * s), (x - 2.8 * s, y + 1.7 * s), (x, y + 3.9 * s),
                          (x + 2.8 * s, y + 1.7 * s), (x + 3.6 * s, y - 5.0 * s)], closed=True, fc="#3a3a3a", ec="none",
                         zorder=3))
    ax.add_patch(Circle((x, y), 1.95 * s, fc="#161616", ec="none", zorder=4))
    for dx in (-0.8, 0.8):
        ax.add_patch(Rectangle((x + dx * s - 0.45 * s, y + 0.08 * s), 0.9 * s, 0.36 * s, fc=BAD, ec="none", zorder=5))


def col3(ax, x, ytop, fills, w, ch, gap, edge=INK2, lw=0.6, hatch0=False, z=3):
    """A thought in the rotated basis: DAS block (3 cells), matched-control block (3), the rest (6)."""
    spans, y = [], ytop
    for b, n in enumerate((3, 3, 6)):
        top = y
        c, a = fills[b]
        for _ in range(n):
            ax.add_patch(Rectangle((x, y - ch), w, ch, fc=c, alpha=a, ec="none", zorder=z))
            ax.add_patch(Rectangle((x, y - ch), w, ch, fc="none", ec=edge, lw=lw, zorder=z + 0.1,
                                   hatch="////" if (hatch0 and b == 0) else None))
            y -= ch
        spans.append((top, y))
        y -= gap
    return spans


def zsplit(ax, x, y, s, own):
    """z2 as one square: its 16-dim subspace part (blue, right) and the rest (own colour, left)."""
    ax.add_patch(plt.Rectangle((x - s / 2, y - s / 2), s / 2, s, fc=own, ec="none", zorder=3))
    ax.add_patch(plt.Rectangle((x, y - s / 2), s / 2, s, fc=CODE, ec="none", zorder=3))
    ax.add_patch(plt.Rectangle((x - s / 2, y - s / 2), s, s, fc="none", ec=INK2, lw=0.7, zorder=4))


def chain(ax, x0, y, step=5.4, size=3.4):
    xs = [x0 + step * k for k in range(6)]
    for k, x in enumerate(xs):
        if k != 1:
            rbox(ax, x - size / 2, y - size / 2, size, size, fc=REST, r=0.6, z=3)
        if k < 5:
            arrow(ax, (x + size / 2 + 0.2, y), (xs[k + 1] - size / 2 - 0.2, y), color=INK3, lw=0.6, ms=4)
    return xs


def runs(ax, x, y, parts, ha="left", z=4):
    """One line of text in several styles: parts = [(text, fontsize, colour, bold)]; ha is 'left' or 'center' at x."""
    r = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    ts, widths = [], []
    for txt, fs, col, bold in parts:
        t = ax.text(0, y, txt, fontsize=fs, color=col, fontweight="bold" if bold else "normal", va="baseline", zorder=z)
        bb = t.get_window_extent(renderer=r)
        widths.append(inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0])
        ts.append(t)
    x0 = x - sum(widths) / 2 if ha == "center" else x
    for t, w in zip(ts, widths):
        t.set_x(x0)
        x0 += w
