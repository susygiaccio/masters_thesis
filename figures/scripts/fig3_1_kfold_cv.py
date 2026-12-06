"""Thesis Figure 3.1: stratified 5-fold cross-validation and pooled out-of-fold predictions.
Each row is one fold: 5 data segments, one (highlighted) held out for evaluation while a fresh
model trains on the other 4; the 5 held-out prediction sets are then pooled into one evaluation
set covering the full dataset, none of which any single fold's model was ever trained on."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from _style import apply_style, save_pdf, COLORS

apply_style()

n_folds = 5
seg_w, seg_h = 0.85, 0.62
seg_gap = 0.12
row_gap = 1.65  # more vertical space between fold rows so "fresh model" doesn't crowd the row above
pred_box_w, pred_box_h = 2.35, 0.85  # height decoupled from seg_h (was tied to it) -- the
# "held-out predictions" text below needs more vertical room now that its font is bigger
x0 = 0.0

fig, ax = plt.subplots(figsize=(10.8, 7.4))

row_ys = [(n_folds - 1 - i) * row_gap for i in range(n_folds)]
segs_span = n_folds * (seg_w + seg_gap) - seg_gap
pred_box_x = x0 + segs_span + 0.55

for fold_idx, y in enumerate(row_ys):
    for seg in range(n_folds):
        x = x0 + seg * (seg_w + seg_gap)
        held_out = (seg == fold_idx)
        fill = COLORS["negative"] + "22" if held_out else COLORS["primary_light"]
        edge = COLORS["negative"] if held_out else COLORS["primary"]
        rect = FancyBboxPatch((x, y - seg_h / 2), seg_w, seg_h,
                               boxstyle="round,pad=0.02,rounding_size=0.05",
                               linewidth=1.3, edgecolor=edge, facecolor=fill, zorder=3)
        ax.add_patch(rect)

    ax.text(x0 - 0.35, y, f"Fold {fold_idx + 1}", ha="right", va="center", fontsize=13,
             color=COLORS["neutral"])

    arrow = FancyArrowPatch((x0 + segs_span + 0.08, y), (pred_box_x - 0.08, y),
                             arrowstyle="-|>", mutation_scale=12,
                             linewidth=1.2, color=COLORS["neutral"])
    ax.add_patch(arrow)
    ax.text(x0 + segs_span + (0.55 / 2), y + 0.42, "fresh\nmodel", ha="center", va="bottom",
             fontsize=10, color=COLORS["neutral"], style="italic", linespacing=1.1)

    pred_box = FancyBboxPatch((pred_box_x, y - pred_box_h / 2), pred_box_w, pred_box_h,
                               boxstyle="round,pad=0.02,rounding_size=0.05",
                               linewidth=1.3, edgecolor=COLORS["secondary"],
                               facecolor=COLORS["secondary_light"], zorder=3)
    ax.add_patch(pred_box)
    ax.text(pred_box_x + pred_box_w / 2, y, "held-out\npredictions", ha="center", va="center",
             fontsize=12, color=COLORS["neutral"], linespacing=1.15)

# legend: train vs. held-out segment colors
legend_y = row_ys[0] + row_gap * 0.78
train_swatch = FancyBboxPatch((x0, legend_y - 0.2), 0.4, 0.4,
                               boxstyle="round,pad=0.02,rounding_size=0.04",
                               linewidth=1.2, edgecolor=COLORS["primary"], facecolor=COLORS["primary_light"])
ax.add_patch(train_swatch)
ax.text(x0 + 0.55, legend_y, "training data (4/5 folds)", ha="left", va="center", fontsize=12,
         color=COLORS["neutral"])
held_swatch = FancyBboxPatch((x0 + 4.1, legend_y - 0.2), 0.4, 0.4,
                              boxstyle="round,pad=0.02,rounding_size=0.04",
                              linewidth=1.2, edgecolor=COLORS["negative"], facecolor=COLORS["negative"] + "22")
ax.add_patch(held_swatch)
ax.text(x0 + 4.65, legend_y, "held-out fold (1/5)", ha="left", va="center", fontsize=12,
         color=COLORS["neutral"])

# converging arrows into the pooled-predictions box at the bottom
pooled_cx = pred_box_x + pred_box_w / 2
pooled_y = row_ys[-1] - row_gap * 0.95
pooled_w, pooled_h = 3.9, 1.1  # height bumped to fit the bigger bold text below
for y in row_ys:
    conn = FancyArrowPatch((pred_box_x + pred_box_w / 2, y - pred_box_h / 2),
                            (pooled_cx, pooled_y + pooled_h / 2),
                            arrowstyle="-", linewidth=1.0, color=COLORS["neutral"], alpha=0.55,
                            connectionstyle="arc3,rad=0.0", zorder=1)
    ax.add_patch(conn)

pooled_box = FancyBboxPatch((pooled_cx - pooled_w / 2, pooled_y - pooled_h / 2), pooled_w, pooled_h,
                             boxstyle="round,pad=0.03,rounding_size=0.08",
                             linewidth=1.7, edgecolor=COLORS["tertiary"],
                             facecolor=COLORS["tertiary_light"], zorder=4)
ax.add_patch(pooled_box)
ax.text(pooled_cx, pooled_y, "Pooled out-of-fold predictions ($n=309$)\nused for every metric in Chapter 5",
         ha="center", va="center", fontsize=13, color=COLORS["neutral"], fontweight="bold",
         linespacing=1.5, zorder=5)

right_edge = max(pred_box_x + pred_box_w, pooled_cx + pooled_w / 2)
ax.set_xlim(x0 - 1.4, right_edge + 0.3)
ax.set_ylim(pooled_y - pooled_h / 2 - 0.3, row_ys[0] + row_gap * 0.95)
ax.axis("off")

save_pdf(fig, "fig3_1_kfold_cv")
print("saved fig3_1_kfold_cv")
