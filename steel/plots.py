import matplotlib as mpl

PALETTE = ["#3B7DD8", "#E07A3F", "#4FA774", "#C0566E", "#9B7FD4", "#46B6C4"]
MODEL_COLORS = {"custom_cnn": "#8A93A6", "efficientnetv2_s": "#E07A3F", "convnext_tiny": "#3B7DD8"}


def set_style():
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#5A5A5A", "axes.linewidth": 0.9,
        "axes.grid": True, "grid.color": "#DCDCDC", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12.5, "axes.titleweight": "bold",
        "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "legend.fontsize": 9, "legend.frameon": False,
        "font.size": 10.5, "savefig.dpi": 150,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
    })
