"""Thesis Figure 2.2: parameter count and vocabulary size comparison, Italian BERT vs XLM-R --
showing the ~170M parameter gap is concentrated in the embedding layer (driven by vocab size)."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
from _style import apply_style, save_pdf, COLORS

apply_style()

models = ["Italian BERT", "XLM-RoBERTa-base"]
colors = [COLORS["primary"], COLORS["secondary"]]
params = [110, 278]        # millions
vocab = [31, 250]          # thousands of subword tokens

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.2))

for ax, values, ylabel, unit in [
    (ax1, params, "Total parameters (millions)", "M"),
    (ax2, vocab, "Vocabulary size (thousands of\nsubword tokens)", "k"),
]:
    bars = ax.bar(models, values, color=colors, width=0.55, zorder=3)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.02,
                 f"{v}{unit}", ha="center", va="bottom", fontsize=15, color=COLORS["neutral"])
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_ylim(0, max(values) * 1.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=COLORS["neutral_light"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelsize=13)

fig.suptitle("Most of the parameter gap is concentrated in the embedding layer,\nnot the 12-layer Transformer body (architecturally near-identical between the two)",
             fontsize=16, color=COLORS["neutral"], y=1.04, style="italic")
fig.tight_layout(w_pad=4.5)  # more horizontal space between the two panels (w_pad default was ~1)
save_pdf(fig, "fig2_2_param_vocab")
print("saved fig2_2_param_vocab")
