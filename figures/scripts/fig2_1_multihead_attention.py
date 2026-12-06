"""Thesis Figure 2.1 (split into three parts, one per head, so the figure doesn't dominate a
whole page as one tall stacked image): multi-head self-attention -- the same query token
attending to every token in the sequence, shown across three heads with different (illustrative)
weight patterns, to make the point that different heads specialize in different relationships.

Each attention connection is drawn as its own parabolic arc, peak height proportional to the
horizontal distance from the query -- this is what makes each connection visually distinct
instead of every line overlapping into one flat band near the query.

Saves three separate files: fig2_1a/b/c_multihead_attention_head{1,2,3}. The shared
"line thickness/opacity = attention weight" explanation is NOT repeated on every panel --
it belongs in the caption of the third (last) figure in the actual LaTeX document, since all
three are meant to be captioned once as a set, not three times individually.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from _style import apply_style, save_pdf, COLORS

apply_style()

tokens = ["The", "cat", "sat", "on", "the", "mat"]
query_idx = 2  # "sat"

head_weights = {
    "Head 1 - local / adjacent tokens":      [0.03, 0.30, 0.05, 0.42, 0.12, 0.08],
    "Head 2 - broad, near-uniform":          [0.15, 0.18, 0.16, 0.17, 0.17, 0.17],
    "Head 3 - long-range dependency":        [0.05, 0.58, 0.06, 0.05, 0.05, 0.21],
}

box_top = 0.28
peak_height_base = 0.35
peak_height_gain = 1.15
max_curve_y = box_top + peak_height_base + peak_height_gain
title_y = max_curve_y + 0.18   # comfortably above the tallest arc, not through it
YLIM = (-0.5, title_y + 0.35)  # headroom above the title text itself

file_suffixes = ["a_head1", "b_head2", "c_head3"]

for suffix, (head_name, weights) in zip(file_suffixes, head_weights.items()):
    fig, ax = plt.subplots(figsize=(8, 2.7))

    xs = [1.15 * i for i in range(len(tokens))]
    qx = xs[query_idx]
    max_dist = max(abs(x - qx) for x in xs)

    for x, w in zip(xs, weights):
        if x == qx:
            continue
        dist = abs(x - qx)
        peak_height = peak_height_base + peak_height_gain * (dist / max_dist)
        t = np.linspace(0, 1, 60)
        curve_x = qx + (x - qx) * t
        curve_y = box_top + peak_height * 4 * t * (1 - t)
        ax.plot(curve_x, curve_y, color=COLORS["primary"], linewidth=0.8 + 5.5 * w,
                 alpha=0.3 + 0.55 * w, solid_capstyle="round", zorder=2)

    for x, tok, i in zip(xs, tokens, range(len(tokens))):
        is_query = (i == query_idx)
        fill = COLORS["secondary_light"] if is_query else COLORS["neutral_light"]
        edge = COLORS["secondary"] if is_query else COLORS["neutral"]
        box = FancyBboxPatch((x - 0.4, -0.28), 0.8, 0.56,
                              boxstyle="round,pad=0.03,rounding_size=0.05",
                              linewidth=1.3, edgecolor=edge, facecolor=fill, zorder=3)
        ax.add_patch(box)
        ax.text(x, 0, tok, ha="center", va="center", fontsize=13, color=COLORS["neutral"], zorder=4)

    # Left-align at the same x as the leftmost token box, rather than ax.set_title()'s default
    # centering -- centering reads as inconsistent across the three panels precisely because
    # "Head 2 - broad, near-uniform" is shorter than the other two titles: centered, it ends up
    # visually in a different place relative to the box row even though it's mathematically
    # centered the same way. Left-aligning removes that ambiguity entirely.
    # Placed at title_y, comfortably above the tallest arc, so the text never crosses a curve.
    ax.text(xs[0] - 0.4, title_y, head_name, ha="left", va="bottom", fontsize=14,
             color=COLORS["neutral"])
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_ylim(*YLIM)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    fig.tight_layout()
    save_pdf(fig, f"fig2_1{suffix}_multihead_attention")
    print(f"saved fig2_1{suffix}_multihead_attention")
