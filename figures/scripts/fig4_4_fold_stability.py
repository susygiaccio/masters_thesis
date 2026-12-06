"""Thesis Figure 4.4: per-fold accuracy stability across the five full-fine-tuning models --
one box (quartiles/median/whiskers) per model, with the individual fold values overlaid as dots
so no information from the raw 5 numbers is lost. Makes fold-to-fold variance (e.g. mBERT's
std=0.20 vs MrBERT/XLM-R's ~0.06) visible directly as box/whisker height, rather than only as a
std number in prose/Table 4.1."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from _style import apply_style, save_pdf, COLORS

apply_style()
mpl.rcParams.update({"font.size": 14})  # bumped again (was 13) -- affects the y tick labels + ylabel below

# same order/values as Table 4.1. mDeBERTa-v3-base, BERT-italiano, and mBERT use each model's
# second (fold-column-saving) re-run -- the harmonized numbers also used in Table 4.1 and the real
# ROC-curve figures, so this chart, the table, and those curves all agree exactly. XLM-RoBERTa-base
# and MrBERT were never rerun, so their fold accuracies are unchanged from results/model_results.xlsx.
models = ["mDeBERTa-v3-base", "XLM-RoBERTa-base", "Monolingual BERT", "MrBERT", "mBERT"]
fold_accs = {
    "mDeBERTa-v3-base": [0.7903, 0.7097, 0.8387, 0.7581, 0.8689],
    "XLM-RoBERTa-base": [0.8226, 0.8065, 0.6613, 0.6774, 0.7213],
    "Monolingual BERT": [0.8065, 0.7742, 0.6774, 0.7097, 0.459],
    "MrBERT":           [0.6774, 0.5484, 0.7097, 0.6774, 0.6230],
    "mBERT":            [0.7419, 0.6613, 0.7419, 0.2581, 0.7705],
}
# the three longer names wrapped onto two lines (split at an existing hyphen) so the tick-label
# font below can go bigger without adjacent labels crowding into each other -- shown only on the
# x-axis (the dict key above stays the un-wrapped name, since that's also used to look up data)
xtick_labels = {
    "mDeBERTa-v3-base": "mDeBERTa-v3-\nbase",
    "Monolingual BERT": "Monolingual\nBERT",
    "XLM-RoBERTa-base": "XLM-RoBERTa-\nbase",
}
majority_baseline = 230 / 309  # always predicting "negative" (Chapter 1)

fig, ax = plt.subplots(figsize=(8.0, 5.0))

# one box per model: median line + IQR box + whiskers extending to the min/max within
# 1.5*IQR (matplotlib's standard boxplot convention) -- with only 5 folds per model this is a
# small sample for quartiles, but it's a standard, easily-read way to show the spread at a glance.
box_data = [fold_accs[m] for m in models]
bp = ax.boxplot(box_data, positions=range(len(models)), widths=0.45, patch_artist=True,
                 zorder=3, showfliers=False,
                 boxprops=dict(facecolor=COLORS["primary_light"], edgecolor=COLORS["primary"], linewidth=1.4),
                 medianprops=dict(color=COLORS["secondary"], linewidth=2.2),
                 whiskerprops=dict(color=COLORS["primary"], linewidth=1.4),
                 capprops=dict(color=COLORS["primary"], linewidth=1.4),
                 capwidths=[0.22] * len(models))

# fixed (non-random) small horizontal offsets for the 5 folds, so the overlaid points don't stack
# exactly on top of each other but stay reproducible run to run. White edges make each dot read
# clearly as its own marker even where two folds land close together or on top of the box fill.
jitter = [-0.1, -0.05, 0.0, 0.05, 0.1]
for x, model in enumerate(models):
    accs = fold_accs[model]
    xs = [x + j for j in jitter]
    ax.scatter(xs, accs, color=COLORS["neutral"], s=26, alpha=0.85, zorder=4,
                edgecolor=COLORS["background"], linewidth=0.6)

# majority-class baseline reference. Label placed just outside the right edge of the plot axes
# (in axes-fraction x, data-coordinate y via get_yaxis_transform) rather than inside the data
# area -- every in-plot position at this y-level ends up under or right next to one of the
# boxes/whiskers, so anchoring it off to the side is the only way to keep it clear of all of them.
ax.axhline(majority_baseline, color=COLORS["neutral"], linestyle=":", linewidth=1.2, zorder=1)
# two shorter lines instead of one long one, to keep the label compact; multialignment="center"
# centers the shorter "(74.4%)" line under the longer one rather than flushing it left.
ax.text(1.02, majority_baseline, "majority class\nbaseline (74.4%)",
         transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=11,
         color=COLORS["neutral"], clip_on=False, linespacing=1.3, multialignment="center")

ax.set_xticks(range(len(models)))
ax.set_xticklabels([xtick_labels.get(m, m) for m in models], fontsize=12.5, multialignment="center")
ax.set_ylabel("Fold accuracy")
ax.set_ylim(0.2, 0.95)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(COLORS["neutral"])
ax.spines["bottom"].set_color(COLORS["neutral"])
ax.yaxis.grid(True, color=COLORS["neutral_light"], linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(axis="both", length=0)

# small legend -- given an opaque background (frameon=True + solid facecolor) since it sits
# directly on top of the horizontal gridlines in the lower-left corner, and those were showing
# through the legend text/swatches when the legend had no background at all.
box_handle = plt.Rectangle((0, 0), 1, 1, facecolor=COLORS["primary_light"],
                            edgecolor=COLORS["primary"], linewidth=1.3, label="IQR across folds")
median_handle = plt.Line2D([0], [0], color=COLORS["secondary"], linewidth=2.2, label="median")
dot_handle = plt.Line2D([0], [0], marker="o", linestyle="none", color=COLORS["neutral"],
                          markersize=5.5, label="individual fold")
legend = ax.legend(handles=[box_handle, median_handle, dot_handle], loc="lower left",
                    frameon=True, fontsize=11, borderpad=0.7)
legend.get_frame().set_facecolor(COLORS["background"])
legend.get_frame().set_edgecolor(COLORS["neutral_light"])
legend.get_frame().set_linewidth(0.8)
legend.set_zorder(6)

save_pdf(fig, "fig4_4_fold_stability")
print("saved fig4_4_fold_stability")
