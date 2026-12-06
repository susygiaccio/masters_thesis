"""Thesis Figure 4.1: schematic ROC curve illustrating AUC and the Youden-optimal threshold.
Illustrative only (a smooth, generic curve, not any specific model's real predictions) -- real
per-model ROC curves/results appear later in this chapter with actual numbers."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib as mpl
from _style import apply_style, save_pdf, COLORS

apply_style()
mpl.rcParams.update({"font.size": 13})  # modest bump (was 11) -- affects the tick labels below

# the "chance level" label sits inside the semi-transparent AUC fill, so a plain white box
# behind it would show up as a mismatched patch -- blend the fill color the same way
# matplotlib's alpha compositing does, so the label's background matches the fill exactly
_fill_alpha = 0.65
_fill_rgb = np.array(mcolors.to_rgb(COLORS["primary_light"]))
_bg_rgb = np.array(mcolors.to_rgb(COLORS["background"]))
_label_bg = tuple(_fill_alpha * _fill_rgb + (1 - _fill_alpha) * _bg_rgb)

t = np.linspace(0, 1, 400)
fpr = t
tpr = t ** 0.3  # illustrative concave curve bowed toward the top-left, i.e. a "good" classifier

# Youden index: the point on the curve maximizing sensitivity + specificity - 1,
# i.e. the vertical distance (tpr - fpr) between the curve and the chance diagonal
j = tpr - fpr
youden_idx = int(np.argmax(j))
youden_fpr, youden_tpr = fpr[youden_idx], tpr[youden_idx]

fig, ax = plt.subplots(figsize=(6.2, 6.2))

# shaded AUC area
ax.fill_between(fpr, 0, tpr, color=COLORS["primary_light"], alpha=0.65, zorder=1)

# chance-level diagonal -- rotation=45 matches the line's true on-screen angle exactly,
# since the axes use equal aspect on a square [0,1]x[0,1] box (not an arbitrary eyeballed angle)
ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["neutral"], linewidth=1.3, zorder=2)
ax.text(0.38, 0.38, r"chance level ($\mathrm{AUC} = 0.5$)", rotation=45, ha="center", va="center",
         fontsize=10, color=COLORS["neutral"], zorder=3,
         bbox=dict(facecolor=_label_bg, edgecolor="none", pad=2.0))

# ROC curve
ax.plot(fpr, tpr, color=COLORS["primary"], linewidth=2.3, zorder=3)
ax.text(0.58, 0.965, "ROC curve", fontsize=11.5, color=COLORS["primary"], ha="left", va="center")

# AUC label inside the shaded region, well clear of both the diagonal and the curve
ax.text(0.42, 0.2, "AUC", fontsize=16, color=COLORS["primary"], style="italic",
         ha="center", va="center", zorder=4)

# Youden-optimal point: marker plus a dotted connector down to the diagonal, showing the
# tpr - fpr gap the index maximizes
ax.plot([youden_fpr, youden_fpr], [youden_fpr, youden_tpr], color=COLORS["secondary"],
         linewidth=1.3, linestyle=":", zorder=4)
ax.scatter([youden_fpr], [youden_tpr], s=60, color=COLORS["secondary"],
            edgecolor=COLORS["neutral"], linewidth=1.0, zorder=5)
# label placed above the curve (the point already sits ON the curve, so straight up-left from
# it is unshaded white space -- clear of both the diagonal and the fill, unlike a label placed
# toward the diagonal's side of the point)
ax.annotate("Youden-optimal\nthreshold", xy=(youden_fpr, youden_tpr),
             xytext=(0.33, 0.85),
             fontsize=10.5, color=COLORS["secondary"], ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color=COLORS["secondary"], linewidth=1.0), zorder=5)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel(r"False Positive Rate (1 - Specificity)", fontsize=12.5)
ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12.5)
ax.set_aspect("equal")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

save_pdf(fig, "fig4_1_roc_auc_youden")
print("saved fig4_1_roc_auc_youden")
