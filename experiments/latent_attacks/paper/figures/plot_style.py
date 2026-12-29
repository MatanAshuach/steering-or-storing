"""Colours, route names and axis style shared by the plots (Figures 4, 5, 8 and 10)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[3] / "figures"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3de", "#ffffff"
COL = {"code": "#2a78d6", "gain_matched": "#eb6834", "random": "#1baf7a", "max_gain": "#eda100", "complement": "#e87ba4",
       "free": "#8a8984"}
NAME = {"code": "DAS subspace (16-d)", "gain_matched": "matched control (16-d)", "random": "random (16-d)",
        "max_gain": "max-gain (16-d)", "complement": "complement (752-d)", "free": "unrestricted"}
ORDER = ["free", "complement", "code", "max_gain", "gain_matched", "random"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False})


def style(ax, ygrid=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name, dpi=220):
    fig.savefig(FIGURES / f"{name}.pdf", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
