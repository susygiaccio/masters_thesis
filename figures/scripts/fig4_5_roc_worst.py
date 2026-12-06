"""Thesis Figure 4.5: real ROC curve for the worst/least stable model (mBERT, full fine-tuning),
built from its actual pooled out-of-fold predictions (results/oof_predictions/mBERTv2.csv). This is the
model's second re-run (with a fold column added to the saved CSV) -- these are the same,
harmonized numbers reported in Table 4.1 (AUC 0.6854), so this figure and the table agree exactly."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import matplotlib as mpl
from _style import apply_style, save_pdf, COLORS

apply_style()
mpl.rcParams.update({"font.size": 13})  # modest bump (was 11) -- affects the tick labels below

df = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "..", "results", "oof_predictions", "mBERTv2.csv"))
fpr, tpr, thresholds = roc_curve(df["y_true"], df["y_prob"])
auc = roc_auc_score(df["y_true"], df["y_prob"])

j = tpr - fpr
best_idx = j.argmax()
youden_fpr, youden_tpr = fpr[best_idx], tpr[best_idx]

fig, ax = plt.subplots(figsize=(6.2, 6.2))

ax.fill_between(fpr, 0, tpr, color=COLORS["primary_light"], alpha=0.65, zorder=1)
ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["neutral"], linewidth=1.3, zorder=2)
ax.plot(fpr, tpr, color=COLORS["primary"], linewidth=2.3, zorder=3)
ax.text(0.5, 0.06, f"AUC = {auc:.4f}", fontsize=14, color=COLORS["primary"], style="italic",
         ha="center", va="center", zorder=4)

ax.plot([youden_fpr, youden_fpr], [youden_fpr, youden_tpr], color=COLORS["secondary"],
         linewidth=1.3, linestyle=":", zorder=4)
ax.scatter([youden_fpr], [youden_tpr], s=60, color=COLORS["secondary"],
            edgecolor=COLORS["neutral"], linewidth=1.0, zorder=5)
ax.annotate("Youden-optimal\nthreshold", xy=(youden_fpr, youden_tpr),
             xytext=(youden_fpr + 0.25, youden_tpr - 0.1),
             fontsize=10.5, color=COLORS["secondary"], ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color=COLORS["secondary"], linewidth=1.0), zorder=5)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel(r"False Positive Rate (1 - Specificity)", fontsize=12.5)
ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12.5)
ax.set_title("mBERT (worst/least stable model)", fontsize=13, color=COLORS["neutral"], pad=10)
ax.set_aspect("equal")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

save_pdf(fig, "fig4_5_roc_worst")
print(f"saved fig4_5_roc_worst (AUC={auc:.4f})")
