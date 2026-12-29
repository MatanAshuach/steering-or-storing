"""Figure 2: two procedures that never see each other favor the same 16 dimensions.

  python fig02_two_procedures.py
"""
import json

import numpy as np
from matplotlib.patches import Circle, Polygon

from schematic_style import (BAD, CODE, FIGURES, GM, GRID, HERE, INK, INK2, INK3, PANEL, PANEL_BAD, PANEL_CODE, RAND, REST,
                             SURF, arrow, col3, plt, rbox)

plt.rcParams.update({"hatch.linewidth": 0.5})
SHARES = json.load(open(HERE / "data" / "energy_shares.json"))["C21"]  # GPT-2 Coconut
SH = {k: SHARES[k]["mean"] for k in ("code", "gain_matched", "random16")}
SH["rest"] = 1 - SH["code"] - SH["gain_matched"]


def blob(cx, cy, rx, ry, seed, n=400, wob=0.07):
    """A smooth irregular closed outline."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + sum(wob / k * np.cos(k * t + rng.uniform(0, 2 * np.pi)) for k in (2, 3, 4, 5))
    return np.c_[cx + rx * r * np.cos(t), cy + ry * r * np.sin(t)]


def dent(poly, cx, cy, t0, depth, width):
    """Pull the outline toward (cx, cy) around angle t0 (radians): a smooth inward bump of relative depth."""
    t = np.arctan2(poly[:, 1] - cy, poly[:, 0] - cx)
    d = np.angle(np.exp(1j * (t - t0)))
    return np.c_[cx, cy] + (poly - (cx, cy)) * (1 - depth * np.exp(-(d / width) ** 2))[:, None]


def area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def inside(poly, pts):
    from matplotlib.path import Path as MPath
    return MPath(poly).contains_points(pts)


def scatter_in(poly, n, rng, avoid=(), margin=0.5, mind=0.9):
    """n roughly evenly spread points inside poly, away from the discs in avoid [(x, y, r)]."""
    lo, hi = poly.min(0), poly.max(0)
    pts = []
    shrunk = poly.mean(0) + (poly - poly.mean(0)) * 0.93
    for _ in range(40000):
        p = rng.uniform(lo, hi)
        if not inside(shrunk, p[None])[0]:
            continue
        if any(np.hypot(*(p - (x, y))) < r + margin for x, y, r in avoid):
            continue
        if pts and np.min(np.hypot(*(np.array(pts) - p).T)) < mind:
            continue
        pts.append(p)
        if len(pts) == n:
            break
    return np.array(pts)


def sunflower(cx, cy, r, n):
    """n evenly packed points in a disc (Vogel's spiral)."""
    k = np.arange(n) + 0.5
    rr = r * np.sqrt(k / n)
    th = k * np.pi * (3 - np.sqrt(5))
    return np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)]


def side_panels(ax, ybot):
    """The two side panels, one per procedure; returns the arrow anchors."""
    soft = [(CODE, 0.5), (GM, 0.45), (REST, 0.5)]
    w, ch, gap = 1.5, 0.62, 0.25
    rbox(ax, 0.3, ybot, 20.3, 23.2 - ybot, fc=PANEL_CODE, r=0.8, z=0)
    ax.text(1.0, 22.6, "Interpretability: DAS", fontsize=8.4, fontweight="bold", va="top", color=CODE)
    ax.text(1.0, 20.7, "Finds the block that swaps\nthe first intermediate value", fontsize=6.4, color=INK2, va="top",
            linespacing=1.1)
    xe, xq, top = 2.6, 10.6, 16.6
    col3(ax, xe, top, [(CODE, 0.95), (REST, 0.3), (REST, 0.3)], w, ch, gap, edge=INK3, lw=0.4, hatch0=True)
    sq = col3(ax, xq, top, soft, w, ch, gap, hatch0=True)
    ax.text(xe + w / 2, 6.6, "Edited\nquestion\n(\\$18: value 44)", ha="center", va="top", fontsize=5.6, color=INK2,
            linespacing=1.05)
    ax.text(xq + w / 2, 6.6, "$z_2$ of the\nquestion\n(\\$19: value 45)", ha="center", va="top", fontsize=5.6,
            color=INK2, linespacing=1.05)
    m = (sq[0][0] + sq[0][1]) / 2
    arrow(ax, (xe + w + 0.3, m), (xq - 0.3, m), color=CODE, lw=1.5, ms=8)
    ax.text((xe + w + xq) / 2, m + 0.45, "Swap", ha="center", va="bottom", fontsize=6.6, color=CODE)
    arrow(ax, (xq + w + 0.5, 11.1), (xq + w + 2.6, 11.1), ms=7)
    rbox(ax, 14.9, 9.8, 3.6, 2.6, fc=SURF, ec=CODE, lw=1.2, r=0.5, z=3)
    ax.text(16.7, 11.1, "37", ha="center", va="center", fontsize=9, fontweight="bold", zorder=4)
    ax.text(16.7, 9.2, "Answer follows\nthe swapped value", ha="center", va="top", fontsize=5.6, color=INK2,
            linespacing=1.05)
    rx = 49.4
    rbox(ax, rx, ybot, 20.3, 23.2 - ybot, fc=PANEL_BAD, r=0.8, z=0)
    ax.text(rx + 0.7, 22.6, "Adversary: targeted attack", fontsize=8.4, fontweight="bold", va="top", color=BAD)
    ax.text(rx + 0.7, 20.7, "Never sees DAS or the edited question", fontsize=6.4, color=INK2, va="top")
    xz, xd = rx + 2.2, rx + 8.6
    col3(ax, xz, top, soft, w, ch, gap)
    sd = col3(ax, xd, top, [(BAD, 0.95), (BAD, 0.55), (BAD, 0.15)], w, ch, gap, edge=INK, lw=0.6)
    ax.text(xz + w / 2, 6.6, "$z_2$ of the\nquestion\n(\\$19)", ha="center", va="top", fontsize=5.6, color=INK2,
            linespacing=1.05)
    ax.text(xd + w / 2, 6.6, "Smallest edit $\\delta$\nfound (darker =\nmore energy)", ha="center", va="top", fontsize=5.6,
            color=BAD, linespacing=1.05)
    ax.text((xz + w + xd) / 2, 11.1, "+", ha="center", va="center", fontsize=12, color=INK2)
    arrow(ax, (xd + w + 0.5, 11.1), (xd + w + 2.6, 11.1), ms=7)
    rbox(ax, rx + 13.0, 9.8, 3.6, 2.6, fc=SURF, ec=BAD, lw=1.2, r=0.5, z=3)
    ax.text(rx + 14.8, 11.1, "37", ha="center", va="center", fontsize=9, fontweight="bold", zorder=4)
    ax.text(rx + 14.8, 9.2, "The search\nreaches the target", ha="center", va="top", fontsize=5.6, color=INK2,
            linespacing=1.05)
    # under the vectors: the running example, so 44/45 and 37/38 are explained
    qs = dict(ha="left", va="top", fontsize=5.1, color=INK2, linespacing=1.2, zorder=4)
    rbox(ax, 0.9, ybot + 0.35, 19.1, 3.5, fc=SURF, ec=GRID, lw=0.6, r=0.4, z=3)
    ax.text(1.4, ybot + 3.6, "Q: Pots \\$19 (edited: \\$18), soil \\$26, \\$7 off. Total?\n"
            "Original: 19 + 26 = 45, then 45 − 7 = 38\n"
            "Edited:   18 + 26 = 44, then 44 − 7 = 37", **qs)
    rbox(ax, rx + 0.6, ybot + 0.35, 19.1, 3.5, fc=SURF, ec=GRID, lw=0.6, r=0.4, z=3)
    ax.text(rx + 1.1, ybot + 3.6, "Same question (\\$19), text unchanged\n"
            "Clean answer 38; the attack's target is 37\n"
            "(the answer of the edited question)", **qs)
    return (xq + w / 2, sq[0][0] + 0.2), (xd + w / 2, sd[0][0] + 0.2)


def text_avoid(ax, t, step=0.5):
    """Small discs covering a drawn text's box (data units), so the scattered dots stay off it."""
    bb = t.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
    xs = np.arange(bb.x0, bb.x1 + step, step)
    ys = np.arange(bb.y0, bb.y1 + step, step)
    return [(x, y, step * 0.6) for x in xs for y in ys]


def rich_line(ax, xc, y, parts, **kw):
    """One centred line built from (text, bold) segments, so single phrases can be set in bold."""
    r = ax.figure.canvas.get_renderer()
    ts = [ax.text(0, y, t, fontweight="bold" if b else "normal", ha="left", va="bottom", **kw) for t, b in parts]
    ws = [t.get_window_extent(r).transformed(ax.transData.inverted()).width for t in ts]
    x = xc - sum(ws) / 2
    for t, w in zip(ts, ws):
        t.set_x(x)
        x += w


def main():
    """Centre panel: the outline is the thought (area = dims), split into the DAS subspace, its matched control and the
    rest; the random disc sits outside as a reference. Red dots: shares of the edit's energy."""
    fig = plt.figure(figsize=(7.0, 2.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 70)
    ax.set_ylim(-1.0, 24.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ybot = -0.7
    pq, pd = side_panels(ax, ybot)
    cx = 35.0
    rbox(ax, 21.0, ybot, 28.0, 23.2 - ybot, fc=PANEL, r=0.8, z=0)
    ax.text(cx, 22.6, "Where they meet", fontsize=8.4, fontweight="bold", va="top", ha="center")
    ax.text(cx, 20.7, "Thought $z_2$: area = number of dims (768)",
            fontsize=5.9, color=INK2, va="top", ha="center", linespacing=1.1)
    # the bottom right of the outline curves in, making room for the random reference disc
    poly = dent(blob(cx, 10.9, 12.6, 6.0, seed=4, wob=0.05), cx, 10.9, -0.7, 0.13, 0.9)
    r = np.sqrt(area(poly) * 16 / 768 / np.pi)          # each disc covers 16 of the 768 dims
    ax.add_patch(Polygon(poly, closed=True, fc="#e9e8e3", ec="#bdbcb6", lw=0.8, zorder=1))
    pos = {"code": (cx - 0.3, 14.1), "gain_matched": (cx - 6.0, 11.6)}
    cols = {"code": CODE, "gain_matched": GM}
    names = {"code": "DAS subspace\n16 dims", "gain_matched": "Matched control\n16 dims, same local\nreadout gain"}
    nudge = {"code": 0.0, "gain_matched": 0.4}   # keeps the matched label inside the outline
    n_in = {k: int(round(100 * SH[k])) for k in pos}
    avoid = [(x, y, r) for x, y in pos.values()]
    for k, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), r, fc=cols[k], alpha=0.25, ec="none", zorder=2))
        ax.add_patch(Circle((x, y), r, fc="none", ec=cols[k], lw=1.1, ls=(0, (3, 1.6)), zorder=4))
        p = sunflower(x, y, r * 0.86, n_in[k])
        ax.scatter(p[:, 0], p[:, 1], s=2.6, color=BAD, lw=0, zorder=5)
        t1 = ax.text(x + nudge[k], y - r - 0.3, f"{SH[k]:.0%}", ha="center", va="top", fontsize=7.0,
                     fontweight="bold", color=cols[k], zorder=6)
        t2 = ax.text(x + nudge[k], y - r - 1.45, names[k], ha="center", va="top", fontsize=5.2, color=cols[k],
                     linespacing=1.05, zorder=6)
        avoid += text_avoid(ax, t1) + text_avoid(ax, t2)
    n_out = 100 - sum(n_in.values())
    t3 = ax.text(cx + 7.6, 10.4, f"Rest of $z_2$\n736 dims · {SH['rest']:.0%}",
                 ha="center", va="center", fontsize=5.4,
                 color=INK2, linespacing=1.05, zorder=6)
    avoid += text_avoid(ax, t3)
    # both procedures point at the same disc: DAS finds it, the attack's energy lands in it
    x, y = pos["code"]
    arrow(ax, pq, (x - r - 0.25, y + 0.5), color=CODE, lw=1.5, ms=9, rad=-0.32)
    arrow(ax, pd, (x + r + 0.25, y + 0.5), color=BAD, lw=1.5, ms=9, rad=0.32)
    t4 = ax.text(x - 0.5, 17.4, "Found here", ha="right", va="bottom", fontsize=5.8, color=CODE, zorder=6)
    t5 = ax.text(x + 0.5, 17.4, "Lands here", ha="left", va="bottom", fontsize=5.8, color=BAD, zorder=6)
    avoid += text_avoid(ax, t4) + text_avoid(ax, t5)
    out = scatter_in(poly, n_out, np.random.default_rng(2), avoid=avoid, margin=0.25, mind=0.95)
    assert len(out) == n_out, len(out)
    ax.scatter(out[:, 0], out[:, 1], s=2.6, color=BAD, lw=0, alpha=0.75, zorder=5)
    style = dict(fontsize=5.6, color=INK2)
    rich_line(ax, cx, 1.6, [("DAS finds the blue disc by swapping values.", False)], **style)
    rich_line(ax, cx, 0.55, [("The attack never sees it", True), (", yet puts ", False),
                             ("far more of its energy", True), (" there", False)], **style)
    rich_line(ax, cx, -0.5, [("than in the orange disc of equal local readout gain.", False)], **style)
    # same disc size, the 2% expected for any 16 of 768 dims
    x, y = 46.7, 4.3
    ax.add_patch(Circle((x, y), r, fc=RAND, alpha=0.25, ec="none", zorder=2))
    ax.add_patch(Circle((x, y), r, fc="none", ec=RAND, lw=1.1, ls=(0, (3, 1.6)), zorder=4))
    p = sunflower(x, y, r * 0.5, 2)
    ax.scatter(p[:, 0], p[:, 1], s=2.6, color=BAD, lw=0, zorder=5)
    ax.text(x - r - 0.4, y, "Random reference\n16 dims · ≈2%\nExpected energy", ha="right", va="center",
            fontsize=5.2, color=RAND, linespacing=1.05, zorder=6)
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"fig02_two_procedures.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
