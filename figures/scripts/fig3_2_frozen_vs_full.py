"""Thesis Figure 3.2: frozen feature extraction vs. full fine-tuning -- which parameters get
updated during training in each regime. The classification head is always trained from scratch in
both regimes (thesis Section 3.2.3); the only difference is whether the pretrained body's own weights are
updated too."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from _style import apply_style, save_pdf, COLORS

apply_style()

n_layers = 4
layer_w, layer_h = 2.5, 0.55
layer_gap = 0.14
head_gap = 0.12
head_h = 1.05  # taller (was 0.7) to fit the classification-head label wrapped onto 4 short lines

fig, axes = plt.subplots(1, 2, figsize=(9.4, 6.2))
panel_specs = [
    ("Frozen feature extraction", True),
    ("Full fine-tuning", False),
]


def draw_stack(ax, frozen):
    y = 0.5
    for i in range(n_layers):
        if frozen:
            fill, edge, hatch = COLORS["neutral_light"], COLORS["neutral"], "////"
        else:
            fill, edge, hatch = COLORS["primary_light"], COLORS["primary"], None
        box = FancyBboxPatch((0, y), layer_w, layer_h,
                              boxstyle="round,pad=0.02,rounding_size=0.04",
                              linewidth=1.3, edgecolor=edge, facecolor=fill, hatch=hatch, zorder=3)
        ax.add_patch(box)
        y += layer_h + layer_gap
    body_top = y - layer_gap

    head_y = body_top + head_gap
    head = FancyBboxPatch((0, head_y), layer_w, head_h,
                           boxstyle="round,pad=0.02,rounding_size=0.05",
                           linewidth=1.6, edgecolor=COLORS["secondary"],
                           facecolor=COLORS["secondary_light"], zorder=4)
    ax.add_patch(head)
    # wrapped onto 4 short lines (rather than 2 longer ones) so it fits the box width at the
    # bigger font -- widening the box instead doesn't help here, since the box width and the
    # panel's overall canvas width are tied together via xlim below (growing one grows the other
    # by the same amount, cancelling out).
    ax.text(layer_w / 2, head_y + head_h / 2, "Classification\nhead\n(always newly\ninitialised)",
             ha="center", va="center", fontsize=11, color=COLORS["neutral"], linespacing=1.25, zorder=5)
    # short connector so the head reads as sitting on top of the stack, not as a separate shape
    ax.plot([layer_w / 2, layer_w / 2], [body_top, head_y], color=COLORS["neutral"], linewidth=1.0, zorder=2)

    return 0.5, body_top, head_y, head_y + head_h


for ax, (title, frozen) in zip(axes, panel_specs):
    body_bottom, body_top, head_y, panel_top = draw_stack(ax, frozen)

    # bracket + label to the left of the pretrained body
    bracket_x = -0.55
    ax.plot([bracket_x, bracket_x], [body_bottom, body_top], color=COLORS["neutral"], linewidth=1.0)
    ax.plot([bracket_x, bracket_x + 0.12], [body_bottom, body_bottom], color=COLORS["neutral"], linewidth=1.0)
    ax.plot([bracket_x, bracket_x + 0.12], [body_top, body_top], color=COLORS["neutral"], linewidth=1.0)
    # multialignment="center" centers each line relative to the others (rather than the default
    # ragged-left look that ha="right" alone gives multi-line text, since "Pre-trained" is
    # shorter than the other two lines) while still anchoring the whole block's right edge at
    # the same x position next to the bracket.
    ax.text(bracket_x - 0.15, (body_bottom + body_top) / 2, "Pre-trained\nTransformer body\n($\\times$12 layers)",
             ha="right", va="center", fontsize=12, color=COLORS["neutral"], linespacing=1.25,
             rotation=0, multialignment="center")

    # single label to the right of the head: always trainable, in both panels
    # (0.2 -> 0.4: a bit more breathing room between the box edge and this label)
    ax.text(layer_w + 0.4, head_y + head_h / 2, "always trainable", ha="left", va="center",
             fontsize=11, color=COLORS["secondary"], style="italic")

    status = "frozen, no gradient updates" if frozen else "fully updated, gradient updates applied"
    status_color = COLORS["neutral"] if frozen else COLORS["primary"]
    ax.text(layer_w / 2, body_bottom - 0.35, status, ha="center", va="top", fontsize=12,
             color=status_color, style="italic")

    ax.set_xlim(-2.6, layer_w + 2.2)
    ax.set_ylim(body_bottom - 0.75, panel_top + 0.35)
    ax.axis("off")
    ax.set_title(title, fontsize=15, color=COLORS["neutral"], pad=12)

fig.tight_layout(w_pad=0.3)  # less horizontal space between the two panels (default pad is ~1.08)
save_pdf(fig, "fig3_2_frozen_vs_full")
print("saved fig3_2_frozen_vs_full")
