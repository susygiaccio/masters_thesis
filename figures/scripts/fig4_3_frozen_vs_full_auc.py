"""Thesis Figure 4.3: full fine-tuning vs. frozen-base AUC, for the two models re-tested under
the identical CLASS_WEIGHT_POWER=0.5 pipeline in both regimes (mDeBERTa-v3-base, mBERT). MrBERT
and XLM-RoBERTa-base's frozen-base numbers predate the class-weight dampening fix and aren't
directly comparable to the dampened full-FT figures, so are deliberately left out of this specific
comparison (see thesis Sections 4.2-4.3)."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from _style import apply_style, save_pdf, COLORS

apply_style()
mpl.rcParams.update({"font.size": 13})  # modest bump (was 11) -- affects tick labels + ylabel below

# full_ft values use each model's second (fold-column-saving) re-run -- the harmonized numbers
# also used in Table 4.1, so this chart agrees with it exactly. Frozen-base numbers were never
# rerun, so they're unchanged.
models = ["mDeBERTa-v3-base", "mBERT"]
full_ft = [0.8675, 0.6854]
frozen = [0.5792, 0.5610]

x = np.arange(len(models))
width = 0.32

fig, ax = plt.subplots(figsize=(6.4, 4.6))

bars_full = ax.bar(x - width / 2, full_ft, width, color=COLORS["primary"], label="Full fine-tuning", zorder=3)
bars_frozen = ax.bar(x + width / 2, frozen, width, color=COLORS["neutral_light"],
                       edgecolor=COLORS["neutral"], linewidth=1.1, label="Frozen feature extraction", zorder=3)

for bars in (bars_full, bars_frozen):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                 f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=11,
                 color=COLORS["neutral"])

ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylabel("AUC")
ax.set_ylim(0, 0.92)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(COLORS["neutral"])
ax.spines["bottom"].set_color(COLORS["neutral"])
ax.yaxis.grid(True, color=COLORS["neutral_light"], linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(axis="both", length=0)
ax.legend(loc="upper right", frameon=False, fontsize=11)

save_pdf(fig, "fig4_3_frozen_vs_full_auc")
print("saved fig4_3_frozen_vs_full_auc")
