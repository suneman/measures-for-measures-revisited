"""The two figures of the README and the SI, from the JSON files that groups.py and
matrices.py write.

    uv run code/figures.py results figures
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib", "numpy"]
# ///
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

results, out = sys.argv[1], sys.argv[2]
INK, MUTED, GRID, BLUE, PALE = "#0b0b0b", "#52514e", "#d8d7d1", "#1757ac", "#9db7d8"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "pdf.fonttype": 42})

# Figure 1: the citation distributions of the ten groups, by surname and by average
g = json.load(open(f"{results}/groups.json"))
lo, hi = np.array(g["lo"]), np.array(g["hi"])
width, centre = hi - lo + 1, np.sqrt(np.maximum(lo, 0.5) * (hi + 0.5))
centre[0] = 0.5                                             # uncited papers, drawn at the left edge
shades = plt.get_cmap("Blues")(np.linspace(0.3, 1, 10))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
fig.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.16, wspace=0.06)
for ax, key, title in zip(axes, ("surname", "average"), ("Sorted by surname", "Sorted by average citations")):
    for k, share in enumerate(np.array(g[key]["share"])):
        density = share / width                             # % of papers with exactly c citations
        ok = density >= 0.01
        ax.plot(centre[ok], density[ok], color=shades[k], lw=1.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([0.5, 1, 10, 100], ["0", "1", "10", "100"]); ax.minorticks_off()
    ax.set_title(title, loc="left", fontsize=10.5, weight="bold")
    ax.set_xlabel("citations in the first five years")
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=3, color=GRID)
axes[0].set_ylabel("% of the group's papers")
axes[0].set_yticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
handles = [plt.Line2D([], [], color=shades[k], lw=1.6) for k in (0, 4, 9)]
axes[0].legend(handles, ["group 1", "group 5", "group 10"], frameon=False, loc="lower left", fontsize=9, labelcolor=MUTED)
fig.savefig(f"{out}/groups.pdf"); fig.savefig(f"{out}/groups.png", dpi=200)

# Figure 2: the matrices. Area of a square = average probability; diagonal dark.
m = json.load(open(f"{results}/matrices_year.json"))["measures"][:6]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.2))
fig.subplots_adjust(left=0.08, right=0.99, top=0.94, bottom=0.09, hspace=0.3, wspace=0.12)
for ax, measure in zip(axes.flat, m):
    T = np.array(measure["T"]) / 100
    for row in range(10):
        for col in range(10):
            side = T[row, col] ** 0.5 * 0.98
            ax.add_patch(plt.Rectangle((col + 1 - side / 2, row + 1 - side / 2), side, side, lw=0,
                                       color=BLUE if row == col else PALE))
    ax.set_xlim(0.4, 10.6); ax.set_ylim(0.4, 10.6); ax.set_aspect("equal")
    ax.set_xticks([1, 5, 10]); ax.set_yticks([1, 5, 10]); ax.tick_params(length=0)
    ax.set_title(f"{measure['name']}: {measure['diagonal']:.0f} of 100", loc="left", fontsize=10.5, weight="bold")
for ax in axes[1]:
    ax.set_xlabel("decile from the whole record")
for ax in axes[:, 0]:
    ax.set_ylabel("decile from the measure")
fig.savefig(f"{out}/matrices.pdf"); fig.savefig(f"{out}/matrices.png", dpi=200)
