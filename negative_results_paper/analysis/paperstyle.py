"""Unified modern figure style for the manuscript.
Import first in every figure script:  `import paperstyle as ps`

Design goals: a clean, contemporary "editorial" look (think Our-World-in-Data /
Datawrapper) that stays on a WHITE background and is maximally readable
in print -- a barely-there warm panel tint to separate the plot area, soft hairline
grid, muted spines, generous type, a cohesive desaturated palette, and small marker
edges so points read crisply. No dark backgrounds, no chartjunk.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from cycler import cycler

# ---- palette (desaturated, cohesive, print-safe) ----
INK    = "#1F2328"   # text / primary
MUTED  = "#8C9196"   # secondary text
HAIR   = "#C9CBC8"   # spines / ticks
FAINT  = "#ECEAE4"   # gridlines
PANEL  = "#FBFAF7"   # faint warm panel tint (still reads white)
CLAY   = "#C75D43"   # warm accent  -> docking / negative / "red"
TEAL   = "#2E7C8A"   # cool accent  -> experimental / positive / "blue"
SAGE   = "#5E9A6B"   # green / pass
SAND   = "#D29A3A"   # amber / borderline
SLATE  = "#566B7E"   # neutral blue-gray
PLUM   = "#8A6E8F"   # extra categorical
ROSE   = "#B86A86"   # extra categorical
PALETTE = [TEAL, CLAY, SAGE, SAND, SLATE, PLUM, ROSE]

# back-compat aliases used by existing scripts
C_DOCK, C_EXP, C_OK, C_WARN = CLAY, TEAL, SAGE, SAND

# ---- diverging colormap for correlation heatmaps: teal -> cream -> clay ----
CMAP_DIV = LinearSegmentedColormap.from_list(
    "ps_div", ["#27606C", "#5E97A0", "#BFD3D2", "#F4F2EC", "#E6B79E", "#CC7B5C", "#A2452C"])
# sequential: cream -> clay
CMAP_SEQ = LinearSegmentedColormap.from_list("ps_seq", ["#F6F3ED", "#E7BD9F", "#C75D43", "#8C3A24"])
# cool sequential: cream -> teal
CMAP_SEQ_TEAL = LinearSegmentedColormap.from_list("ps_seq_teal", ["#F4F4F1", "#A9CBD0", "#4E94A0", "#234E58"])

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": PANEL,
    "savefig.facecolor": "white",
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
    "font.family": "DejaVu Sans", "font.size": 12.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": HAIR,
    "xtick.color": HAIR, "ytick.color": HAIR,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titlepad": 9,
    "axes.labelsize": 12.5, "axes.labelweight": "regular",
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 10.5, "legend.frameon": True, "legend.framealpha": 0.92,
    "legend.facecolor": "white", "legend.edgecolor": FAINT, "legend.borderpad": 0.6,
    "legend.fancybox": True, "legend.handlelength": 1.5, "legend.handletextpad": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.0, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": FAINT, "grid.linewidth": 0.9,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.width": 0.9, "ytick.major.width": 0.9,
    "lines.linewidth": 2.1, "lines.solid_capstyle": "round",
    "lines.markeredgewidth": 0.5, "lines.markeredgecolor": "white",
    "patch.linewidth": 0.7, "patch.edgecolor": "white",
    "scatter.edgecolors": "white",
    "axes.prop_cycle": cycler(color=PALETTE),
})


def polish(ax, ygrid=True, xgrid=False, title=None, subtitle=None):
    """Apply consistent minimal polish to an axis.

    ygrid/xgrid toggle hairline grids; pass title/subtitle for the editorial
    bold-title + muted-subtitle convention.
    """
    ax.set_facecolor(PANEL)
    ax.grid(ygrid, axis="y", color=FAINT, linewidth=0.9)
    ax.grid(xgrid, axis="x", color=FAINT, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, color=HAIR)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(HAIR)
        ax.spines[s].set_linewidth(1.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if title is not None:
        ax.set_title(title, loc="left", fontweight="bold", color=INK, pad=14 if subtitle else 9)
    if subtitle is not None:
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=10.5, color=MUTED)
    return ax


def soft_bars(bars, base=None):
    """Give bar patches a subtle thin white edge for a crisp, modern read."""
    for b in bars:
        b.set_edgecolor("white"); b.set_linewidth(0.8)
    return bars


def annotate_value(ax, x, y, text, color=INK, dy=6, **kw):
    """Place a small value label above a point/bar."""
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(0, dy),
                ha="center", va="bottom", fontsize=10, color=color, **kw)
