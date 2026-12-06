"""Thesis Figure 4.9: raw-threshold vs. Youden-adjusted accuracy for XLM-RoBERTa-base, the one
model in this thesis's fresh, harmonized numbers where the Youden threshold actually makes
accuracy worse -- the Youden index trades negative-class recall for positive-class recall, which
costs more accuracy than it gains since negatives are the majority class (74.4%, Chapter 1).
(Originally this compared two models, BERT-italiano and XLM-RoBERTa-base; after harmonizing
Table 4.1 with the real, fold-column re-run data, BERT-italiano's Youden accuracy (0.69) is no
longer lower than its raw accuracy (0.69), so it no longer fits this specific comparison and was
dropped rather than shown with numbers that don't illustrate the point.)"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
import matplotlib as mpl
from _style import apply_style, save_pdf, COLORS

apply_style()
mpl.rcParams.update({"font.size": 13})

labels = ["Raw threshold\n" + r"($\sim$0.5)", "Youden-adjusted\nthreshold"]
# XLM-RoBERTa-base was never rerun, so these are unchanged from the original Table 4.1 figures.
accs = [0.7379, 0.66]
colors = [COLORS["primary"], COLORS["secondary"]]

fig, ax = plt.subplots(figsize=(4.6, 4.6))

bars = ax.bar(labels, accs, width=0.55, color=colors, zorder=3)

for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{acc:.2f}",
             ha="center", va="bottom", fontsize=12, color=COLORS["neutral"])

ax.set_ylabel("Accuracy")
ax.set_title("XLM-RoBERTa-base", fontsize=13, color=COLORS["neutral"], pad=10)
ax.set_ylim(0, 0.88)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(COLORS["neutral"])
ax.spines["bottom"].set_color(COLORS["neutral"])
ax.yaxis.grid(True, color=COLORS["neutral_light"], linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(axis="both", length=0)

save_pdf(fig, "fig4_9_raw_vs_youden")
print("saved fig4_9_raw_vs_youden")
