"""Thesis Figure 4.7 (replaces the earlier dot plot): real ROC curves for AlBERTina and
AlBERTone, built from each model's actual pooled out-of-fold predictions
(results/oof_predictions/AlBERTina.csv, AlBERTone.csv) -- re-run under each notebook's current default
full-fine-tuning config (not necessarily each model's single best historical row, since the point
is that every configuration tried lands in the same near-chance band). Unlike the dot plot this
replaces, AUC isn't a coordinate on an FPR/TPR plot (it's the area under the curve), so there's no
single vertical/horizontal line for "chance" or the "fair" cutoff here the way the dot plot had --
the chance diagonal already shown *is* that reference, and each curve's own AUC is printed in the
legend for the same comparison."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import matplotlib as mpl
from _style import apply_style, save_pdf, COLORS

apply_style()
mpl.rcParams.update({"font.size": 13})  # modest bump (was 11) -- affects the tick labels below

data_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "oof_predictions")
curves = [
    ("AlBERTina", "AlBERTina.csv", COLORS["primary"]),
    ("AlBERTone", "AlBERTone.csv", COLORS["secondary"]),
]

fig, ax = plt.subplots(figsize=(6.6, 6.6))
ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["neutral_light"], linewidth=1.3, zorder=1)

for label, fname, color in curves:
    df = pd.read_csv(os.path.join(data_dir, fname))
    fpr, tpr, _ = roc_curve(df["y_true"], df["y_prob"])
    auc = roc_auc_score(df["y_true"], df["y_prob"])
    ax.plot(fpr, tpr, color=color, linewidth=2.2, zorder=3, label=f"{label} (AUC = {auc:.3f})")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel(r"False Positive Rate (1 - Specificity)", fontsize=12.5)
ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12.5)
ax.set_aspect("equal")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=11)

save_pdf(fig, "fig4_7_roc_longcontext")
print("saved fig4_7_roc_longcontext")
