import matplotlib as mpl
import matplotlib.pyplot as plt

# NOVA is ordinal, so the four groups share one hue stepped light -> dark.
NOVA_COLORS = {1: "#86b6ef", 2: "#3987e5", 3: "#1c5cab", 4: "#0d366b"}
ACCENT = "#eb6834"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "blue_seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def apply():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": INK_2, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def nova_legend(ax, **kw):
    handles = [mpl.patches.Patch(color=c, label=f"NOVA {g}") for g, c in NOVA_COLORS.items()]
    ax.legend(handles=handles, **kw)
