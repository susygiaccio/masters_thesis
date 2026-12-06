"""Thesis Figure 1.3: class distribution bar chart (230 negative / 79 positive)."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
import matplotlib as mpl
from _style import apply_style, save_pdf, COLORS

apply_style()
# Bump the base text size for this figure specifically (axis label + tick labels below inherit
# from font.size). Unlike fig1_2_pipeline, this chart's canvas width (figsize) is fixed rather
# than computed from label lengths, so simply raising the font size here -- without also growing
# the canvas -- directly increases the text-to-page ratio once LaTeX rescales the image to a
# fixed width, which is what actually makes it print bigger.
mpl.rcParams.update({"font.size": 15})

labels = ["Negative\n(no significant CAD)", "Positive\n(significant CAD)"]
counts = [230, 79]
pcts = [c / sum(counts) * 100 for c in counts]
colors = [COLORS["primary"], COLORS["secondary"]]

fig, ax = plt.subplots(figsize=(5.2, 4.2))
bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="none", zorder=3)

for bar, count, pct in zip(bars, counts, pcts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 6,
             f"{count}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=15,
             color=COLORS["neutral"])

ax.set_ylim(0, 270)
ax.set_ylabel("Number of patients (N = 309)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(COLORS["neutral"])
ax.spines["bottom"].set_color(COLORS["neutral"])
ax.yaxis.grid(True, color=COLORS["neutral_light"], linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(axis="both", length=0)

save_pdf(fig, "fig1_3_class_distribution")
print("saved fig1_3_class_distribution")
