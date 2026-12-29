"""Figure 6: a transplant into a GSM8K-Aug medication question (receiver 123052, donor 172112-E); every number drawn is
checked against the stored records.

  python fig06_medication_transplant.py
"""
import json

from schematic_style import (BAD, CODE, FIGURES, GOOD, HERE, INK, INK2, INK3, PANEL, REST, SURF, arrow, chain, plt, rbox,
                             robot, runs, zsplit)

RES = HERE.parents[3] / "results" / "medication_transplant"
RECV, DONOR = 123052, (172112, "E")


def main():
    r = next(x for x in json.load(open(RES / "donors.json"))["gpt2"]["receivers"] if x["idx"] == RECV)
    row = next(json.loads(l) for l in open(RES / "gpt2" / "run.jsonl") if json.loads(l)["idx"] == RECV)
    k = next(i for i, x in enumerate(r["alt"]) if (x["idx"], x["side"]) == DONOR)
    d, p = dict(r["alt"][k], ans=row["donors"]["alt"][k]["ans"]), row["donors"]["alt"][k]["pred"]
    # the measured facts the picture states
    assert (r["v_old"], r["v_new"], r["ans_old"], r["ans_new"], d["v"], d["ans"]) == ("6", "12", "144", "288", "12", "120")
    assert p["das"] == p["atk"] == r["ans_new"]
    n_rand_stay = sum(p[f"rand{i}"] == r["ans_old"] for i in range(5))
    fs, b = 6.4, 7.0
    lines = [[("8 mg every 4 hours", fs, INK, False)],
             [("24 ÷ 4 = ", fs, INK, False), ("6", b, INK, True), (" doses a day", fs, INK, False)],
             [("for 3 days", fs, INK, False)]]
    res = [("= ", 7.0, INK2, False), ("12", 7.0, CODE, True), (" × 3 × 8", 7.0, INK2, False)]
    unit = "mg"
    dl = [[("3 hours a day × 4 days", fs, INK, False)],
          [("= ", fs, INK, False), ("12", b, CODE, True), (" hours a week", fs, INK, False)]]
    H = 60.0  # 3.35 x 2.01 in
    fig = plt.figure(figsize=(3.35, 3.35 * H / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.canvas.draw()
    yd, yr = 46.4, 20.4
    rbox(ax, 0.6, 36.6, 98.8, H - 37.2, fc=PANEL, r=1.6, z=0)
    rbox(ax, 0.6, 5.4, 98.8, 30.4, fc=PANEL, r=1.6, z=0)
    runs(ax, 2.4, H - 4.2, [("DONOR · ", 7.0, INK2, True), ("John's study plan", 7.0, INK2, False)])
    runs(ax, 2.4, 32.0, [("RECEIVER · ", 7.0, INK2, True), ("a patient's medicine", 7.0, INK2, False)])

    def card(x, y, w, h):
        c = 1.6
        ax.add_patch(plt.Polygon([(x, y), (x + w, y), (x + w, y + h - c), (x + w - c, y + h), (x, y + h)],
                                 closed=True, fc=SURF, ec=INK2, lw=0.8, zorder=2))
    lh = 3.7
    card(2.4, yd - 6.6, 33.0, 13.4)
    for k, parts in enumerate(dl):
        runs(ax, 3.4, yd + 3.0 - k * lh, parts)
    runs(ax, 3.4, yd - 4.8, [(f"answer {d['ans']} hours", 5.8, GOOD, False)])
    card(2.4, yr - 8.6, 33.0, 17.2)
    for k, parts in enumerate(lines):
        runs(ax, 3.4, yr + 5.0 - k * lh, parts)
    runs(ax, 3.4, yr - 6.8, [(f"answer {r['ans_old']} {unit}", 5.8, GOOD, False)])
    for y in (yd, yr):
        arrow(ax, (35.9, y), (37.5, y), ms=5)
        robot(ax, 40.8, y + 1.3, 0.7, happy=True)
        arrow(ax, (44.6, y), (46.2, y), ms=5)
    xs = chain(ax, 48.6, yd, step=4.3, size=3.0)
    chain(ax, 48.6, yr, step=4.3, size=3.0)
    s = 4.2
    for y in (yd, yr):
        zsplit(ax, xs[1], y, s, own=REST)
        ax.text(xs[1] - s / 4, y - s / 2 - 0.3, "$z_2$", ha="center", va="top", fontsize=6.2, fontweight="bold")
    arrow(ax, (xs[1] + s / 4, yd - s / 2 - 0.6), (xs[1] + s / 4, yr + s / 2 + 0.5), color=CODE, lw=1.8, ms=10)
    runs(ax, xs[1] + s / 4 + 2.2, 38.6, [("Inject donor's", 7.0, CODE, True)])
    runs(ax, xs[1] + s / 4 + 2.2, 34.8, [("16D latent component", 7.0, CODE, True)])
    arrow(ax, (xs[-1] + 2.0, yd), (73.8, yd), ms=5, color=INK3)
    ax.text(74.6, yd, f"{d['ans']} h", fontsize=7.0, va="center", color=INK3)
    arrow(ax, (xs[-1] + 2.0, yr), (72.4, yr), ms=5)
    bx, bw = 72.8, 26.0
    rbox(ax, bx, yr - 3.6, bw, 9.6, fc=SURF, ec=BAD, lw=1.5, r=1.6, z=3)
    xc = bx + bw / 2
    runs(ax, xc, yr - 1.0, [(r["ans_new"], 13, INK, True), (f" {unit}", 6.6, INK2, False)], ha="center")
    runs(ax, xc, yr - 6.9, res, ha="center")
    runs(ax, xc, yr - 10.2, [("as if ", 6.0, INK2, False), (r["v_old"], 6.0, INK2, False), (" → ", 6.0, INK2, False),
                             (r["v_new"], 6.0, CODE, True)], ha="center")
    runs(ax, xc, yr - 13.2, [(f"not {r['ans_old']} · not {d['ans']}", 6.0, INK3, False)], ha="center")
    ax.add_patch(plt.Rectangle((2.4, 1.3), 2.0, 2.0, fc=BAD, ec="none"))
    runs(ax, 5.4, 1.5, [(f"DAS or attack-derived → {r['ans_new']} {unit}", 6.0, INK, False)])
    ax.add_patch(plt.Rectangle((55.0, 1.3), 2.0, 2.0, fc=GOOD, ec="none"))
    runs(ax, 58.0, 1.5, [(f"{n_rand_stay}/5 random 16D → {r['ans_old']} {unit}", 6.0, INK, False)])
    fig.savefig(FIGURES / "fig06_medication_transplant.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
