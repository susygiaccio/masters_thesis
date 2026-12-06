"""Thesis Figure 1.1: contextualization comparison -- ELMo (shallow bidirectional,
two separate LMs concatenated) vs. GPT (unidirectional decoder) vs. BERT (deep bidirectional,
masked language modeling). Each panel shows the same 5-token sentence with a target token and
arrows showing what context that target actually conditions on."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from _style import apply_style, save_pdf, COLORS

apply_style()

tokens = ["The", "river", "___", "was", "wide"]
target_idx = 2

fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
panel_titles = ["ELMo - shallow bidirectional\n(two separate LMs, concatenated)",
                "GPT - unidirectional\n(decoder, left-to-right only)",
                "BERT - deep bidirectional\n(masked language modelling)"]


def draw_tokens(ax, highlight_target=True):
    xs = [1.2 * i for i in range(len(tokens))]
    for i, (x, tok) in enumerate(zip(xs, tokens)):
        is_target = (i == target_idx)
        fill = COLORS["secondary_light"] if is_target else COLORS["neutral_light"]
        edge = COLORS["secondary"] if is_target else COLORS["neutral"]
        box = FancyBboxPatch((x - 0.45, -0.32), 0.9, 0.64,
                              boxstyle="round,pad=0.04,rounding_size=0.06",
                              linewidth=1.4, edgecolor=edge, facecolor=fill, zorder=3)
        ax.add_patch(box)
        ax.text(x, 0, tok, ha="center", va="center", fontsize=14,
                 color=COLORS["neutral"], zorder=4,
                 fontweight="bold" if is_target else "normal")
    return xs


def arrow(ax, x1, y1, x2, y2, color, curve=0.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                         linewidth=1.5, color=color, connectionstyle=f"arc3,rad={curve}", zorder=2)
    ax.add_patch(a)


# --- Panel 1: ELMo ---
ax = axes[0]
xs = draw_tokens(ax)
target_x = xs[target_idx]
# forward LM: left-to-right, arrows from tokens before target, arcing above
for i in range(target_idx):
    arrow(ax, xs[i], 0.32, target_x, 0.32, COLORS["primary"], curve=-0.35)
# backward LM: right-to-left, arrows from tokens after target, arcing below.
# Note: arc3's bulge direction is relative to the direction of travel, not absolute left/right --
# since this loop travels right-to-left (mirrored vs. the forward loop above), it needs the same
# curve sign, not the mirrored one, to bulge downward/away symmetrically with the forward arcs.
for i in range(target_idx + 1, len(tokens)):
    arrow(ax, xs[i], -0.32, target_x, -0.32, COLORS["tertiary"], curve=-0.35)
# math-mode escapes ($\rightarrow$/$\leftarrow$), not plain ASCII "->"/"<-": cmr10's text-mode
# (OT1) encoding mis-renders literal ">"/"<" as "¿" -- math mode uses Computer Modern's math
# font instead, which renders arrows correctly and actually looks more like a real arrow too.
ax.text(xs[0], 0.95, r"forward LM $\rightarrow$", color=COLORS["primary"], fontsize=18, ha="left")
ax.text(xs[-1], -0.95, r"$\leftarrow$ backward LM", color=COLORS["tertiary"], fontsize=18, ha="right")
ax.text(target_x, -1.5, "concatenated afterwards\n(not jointly trained)",
         ha="center", fontsize=17, color=COLORS["neutral"], style="italic")

# --- Panel 2: GPT ---
ax = axes[1]
xs = draw_tokens(ax)
target_x = xs[target_idx]
for i in range(target_idx):
    arrow(ax, xs[i], 0.32, target_x, 0.32, COLORS["primary"], curve=-0.3)
ax.text(target_x, -1.5, "only preceding tokens\nare ever visible",
         ha="center", fontsize=17, color=COLORS["neutral"], style="italic")

# --- Panel 3: BERT ---
ax = axes[2]
xs = draw_tokens(ax)
target_x = xs[target_idx]
for i in range(target_idx):
    arrow(ax, xs[i], 0.32, target_x, 0.32, COLORS["secondary"], curve=-0.3)
for i in range(target_idx + 1, len(tokens)):
    arrow(ax, xs[i], -0.32, target_x, -0.32, COLORS["secondary"], curve=-0.3)
ax.text(target_x, -1.5, "left and right context seen\njointly, in a single model",
         ha="center", fontsize=17, color=COLORS["neutral"], style="italic")

for ax, title in zip(axes, panel_titles):
    ax.set_xlim(-0.9, 5.7)
    ax.set_ylim(-2.0, 1.3)
    ax.axis("off")
    ax.set_title(title, fontsize=19, color=COLORS["neutral"], pad=10)

fig.tight_layout()

# add blank space above the titles ONLY (not on every side): save_pdf's pad_inches pads the
# crop evenly on all 4 sides, which also puffed up the bottom margin -- instead, place an
# invisible marker (alpha=0, so nothing is actually drawn) above the titles in figure-fraction
# coordinates. bbox_inches="tight" still measures its extent when deciding where to crop, so it
# pulls the top crop line up to make room for it, while the bottom stays cropped tight as before.
fig.text(0.5, 1.06, " ", transform=fig.transFigure, alpha=0)

save_pdf(fig, "fig1_1_bert_gpt_elmo")
print("saved fig1_1_bert_gpt_elmo")
