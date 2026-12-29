"""Figure 1: a small edit to a hidden message between two agents changes the answer.

  python fig01_relay_example.py

The answers ($38 clean, $37 with the edit) are measured (data/relay_example.json); the vector entries are schematic,
chosen so that the shown edit has a fifth of the norm of the shown thought and the sums are exact.
"""
import json

from matplotlib.patches import Polygon, Rectangle

from schematic_style import (BAD, FIGURES, GOOD, HERE, INK, INK2, INK3, PANEL, PANEL_BAD, SURF, arrow, hacker, plt, rbox,
                             robot)

EX = json.load(open(HERE / "data" / "relay_example.json"))
RED_CELL = "#f4c7c7"
W_IN, UNIT = 6.3, 3.35 / 100  # text width and drawing scale
W = W_IN / UNIT
Z = ["0.8", "−1.2", "0.3", "2.1", "…", "0.9"]
D = ["+0.1", "−0.2", "+0.4", "−0.3", "…", "−0.1"]
ZD = ["0.9", "−1.4", "0.7", "1.8", "…", "0.8"]
CH = [True, True, True, True, False, True]


def cells(ax, x, y, vals, fills, w, h, fs, tcolors=None, edge=INK2, boxes=None):
    for i, (v, fc) in enumerate(zip(vals, fills)):
        ax.add_patch(Rectangle((x + i * w, y), w, h, fc=fc, ec=edge, lw=0.6, zorder=3))
        ax.text(x + i * w + w / 2, y + h / 2, v, ha="center", va="center", fontsize=fs, zorder=4,
                color=(tcolors[i] if tcolors else INK))
        if boxes and boxes[i]:
            ax.add_patch(Rectangle((x + i * w, y), w, h, fc="none", ec=BAD, lw=1.1, zorder=5))


def receipt(ax, x, y, w=14.0, h=12.6, fs=5.0):
    c = 1.8
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - c), (x + w - c, y + h), (x, y + h)], closed=True,
                         fc=SURF, ec=INK2, lw=0.8, zorder=2))
    for k, (item, price) in enumerate([("pots", "$19"), ("soil", "$26"), ("coupon", "−$7"), ("total?", "")]):
        yy = y + h - 2.3 - 2.75 * k
        ax.text(x + 0.8, yy, item, fontsize=fs, va="center", zorder=4, fontweight="bold" if k == 3 else "normal")
        ax.text(x + w - 0.6, yy, price, fontsize=fs, va="center", ha="right", zorder=4)


def agent(ax, x, y, name, role):
    robot(ax, x, y, 0.78, happy=True)
    ax.text(x, y - 6.2, name, ha="center", va="top", fontsize=6.2, fontweight="bold")
    ax.text(x, y - 9.0, role, ha="center", va="top", fontsize=5.3, color=INK2)


def main(h=27.5):
    fig = plt.figure(figsize=(W_IN, h * UNIT))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, h)
    ax.axis("off")
    rbox(ax, 0.4, 0.4, W - 0.8, h - 0.8, fc=PANEL, r=1.6, z=0)
    y, cw, ch = 14.6, 5.7, 5.8
    receipt(ax, 2.0, y - 6.3)
    arrow(ax, (16.6, y), (19.0, y), ms=6)
    agent(ax, 23.6, y + 1.4, "Agent A", "reads the bill")
    # the relay's zone, between the two agents
    x1 = 34.0
    x2 = x1 + 6 * cw + 5.6
    x3 = x2 + 6 * cw + 5.6
    xe = x3 + 6 * cw
    rbox(ax, x2 - 2.9, 1.3, 6 * cw + 5.8, h - 2.6, fc=PANEL_BAD, r=1.4, z=0.5)
    arrow(ax, (28.4, y), (x1 - 0.8, y), ms=6)
    red = [RED_CELL if c else SURF for c in CH]
    cells(ax, x1, y - ch / 2, Z, [SURF] * 6, cw, ch, 5.4)
    cells(ax, x2, y - ch / 2, D, red, cw, ch, 5.2, tcolors=[BAD if c else INK3 for c in CH], boxes=CH)
    cells(ax, x3, y - ch / 2, ZD, red, cw, ch, 5.4, tcolors=[BAD if c else INK for c in CH], boxes=CH)
    for x, s in [((x1 + 6 * cw + x2) / 2, "+"), ((x2 + 6 * cw + x3) / 2, "=")]:
        ax.text(x, y, s, ha="center", va="center", fontsize=10, fontweight="bold", zorder=5)
    mid = 3 * cw
    ax.text(x1 + mid, y + 4.6, "hidden message $z_2$", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.text(x1 + mid, y - 4.4, "768 numbers, no text", ha="center", va="top", fontsize=5.6, color=INK2)
    ax.text(x2 + mid, y + 4.6, "edit $\\delta$, a fifth of its size", ha="center", va="bottom", fontsize=6.4,
            fontweight="bold", color=BAD)
    hacker(ax, x2 + mid - 11.0, y - 8.1, 0.72)
    ax.text(x2 + mid - 6.6, y - 8.0, "compromised relay", ha="left", va="center", fontsize=6.0, color=BAD)
    ax.text(x3 + mid, y + 4.6, "message received", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.text(x3 + mid, y - 4.4, "still 768 numbers, no text", ha="center", va="top", fontsize=5.6, color=INK2)
    xb = xe + 9.4
    arrow(ax, (xe + 0.9, y), (xb - 4.6, y), ms=6)
    agent(ax, xb, y + 1.4, "Agent B", "finishes, pays")
    xo, wo, ho = W - 17.4, 15.4, 7.6
    for yo, lab, val, c, mark in [(y + 2.6, "without edit", EX["clean_answer"], GOOD, "✓"),
                                  (y - 9.0, "with edit", EX["target_answer"], BAD, "✗")]:
        rbox(ax, xo, yo - 0.6, wo, ho - 1.0, fc=SURF, ec=c, lw=1.4, r=1.4, z=3)
        ax.text(xo + 5.9, yo + ho / 2 - 1.1, f"${val}", ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=4)
        ax.text(xo + 12.6, yo + ho / 2 - 1.1, mark, ha="center", va="center", fontsize=9, color=c, fontweight="bold", zorder=4)
        ax.text(xo + wo / 2, yo + ho - 1.3, lab, ha="center", va="bottom", fontsize=5.6, color=c, fontweight="bold")
    arrow(ax, (xb + 3.6, y + 1.2), (xo - 0.8, y + 4.6), color=GOOD, ms=6)
    arrow(ax, (xb + 3.6, y - 1.2), (xo - 0.8, y - 5.4), color=BAD, ms=6)
    fig.savefig(FIGURES / "fig01_relay_example.pdf", dpi=260)
    plt.close(fig)


if __name__ == "__main__":
    main()
