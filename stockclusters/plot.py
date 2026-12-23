import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

BG = "#0b0c1a"


def heatmaps(corr, labels, order, names, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), facecolor=BG)
    fig.subplots_adjust(left=0.05, right=0.9, top=0.86, bottom=0.09, wspace=0.14)
    vmax = np.quantile(corr.to_numpy()[~np.eye(len(corr), dtype=bool)], 0.995)
    for ax, o, title in ((axes[0], sorted(corr.index), "Alphabetical"), (axes[1], list(order), "Grouped")):
        ax.imshow(corr.loc[o, o], cmap="magma", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(o)), o, rotation=90, fontsize=6.5, color="#a5a9c0")
        ax.set_yticks(range(len(o)), o, fontsize=6.5, color="#a5a9c0")
        ax.tick_params(length=0)
        ax.set_title(title, color="white", loc="left", fontsize=12)
        for s in ax.spines.values():
            s.set_visible(False)
    g = labels[order].to_numpy()
    cuts = np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(g)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        axes[1].add_patch(Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False, ec="white", lw=1.6))
        axes[1].text(len(g) + 0.3, (a + b - 1) / 2, names[g[a]], color="white", va="center",
                     fontsize=10, weight="bold")
    fig.text(0.05, 0.94, "Which stocks move together, once the overall market is removed",
             color="white", fontsize=15, weight="bold")
    fig.savefig(path, dpi=130, facecolor=BG)
    plt.close(fig)


def curves(daily, path):
    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor=BG)
    ax.set_facecolor(BG)
    for name, c in zip(daily, ("#8a90a8", "#4cc9f0", "#ffb703")):
        y = (1 + daily[name]).cumprod()
        ax.plot(y, color=c, lw=1.8, label=name)
    ax.legend(frameon=False, labelcolor="white", loc="upper left")
    ax.set_title("Growth of $1, out of sample, after trading costs", color="white", loc="left")
    ax.tick_params(colors="#a5a9c0")
    ax.grid(alpha=0.12)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=BG)
    plt.close(fig)
