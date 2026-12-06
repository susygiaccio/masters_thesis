"""Thesis Figure 4.6: real ROC curve overlay -- monolingual baseline (Italian BERT) vs. the best
and worst multilingual models (mDeBERTa-v3-base, mBERT), built from each model's actual pooled
out-of-fold predictions (results/oof_predictions/*.csv). Directly visualizes RQ2 (Chapter 1): scale and
multilingual pretraining are not, by themselves, predictive of performance here -- one
multilingual model clearly beats the monolingual baseline, the other clearly trails it. All three
models use their second (fold-column-saving) re-run -- the same, harmonized numbers reported in
Table 4.1, so the AUCs shown here agree with it exactly."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import matplotlib as mpl
from _style import apply_style, save_pdf, save_png, COLORS

apply_style()
mpl.rcParams.update({"font.size": 13})  # modest bump (was 11) -- affects the tick labels below

data_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "oof_predictions")
# Italian BERT was gray, then teal (COLORS["tertiary"]) -- but the teal still read too close to
# the blue mDeBERTa curve even after lightening the blue, so it's now a golden yellow instead:
# clearly apart from both blue and amber on the color wheel, not just in lightness.
# Both one-off colors below are local to this script (not a change to the shared palette in
# _style.py), so no other figure is affected.
lighter_blue = "#4C7FB5"
yellow = "#D4AC0D"
curves = [
    ("Italian BERT (monolingual baseline)", "BERTit.csv", yellow, "-"),
    ("mDeBERTa-v3-base (best, multilingual)", "mDeBERTa.csv", lighter_blue, "-"),
    ("mBERT (worst, multilingual)", "mBERTv2.csv", COLORS["secondary"], "-"),
]

fig, ax = plt.subplots(figsize=(6.6, 6.6))
ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["neutral_light"], linewidth=1.3, zorder=1)

for label, fname, color, ls in curves:
    df = pd.read_csv(os.path.join(data_dir, fname))
    fpr, tpr, _ = roc_curve(df["y_true"], df["y_prob"])
    auc = roc_auc_score(df["y_true"], df["y_prob"])
    ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.2, zorder=3,
             label=f"{label} (AUC = {auc:.3f})")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel(r"False Positive Rate (1 - Specificity)", fontsize=12.5)
ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12.5)
ax.set_aspect("equal")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=10.5)

save_pdf(fig, "fig4_6_roc_comparison")
save_png(fig, "fig4_6_roc_comparison")  # PNG copy shown in the README
print("saved fig4_6_roc_comparison")
