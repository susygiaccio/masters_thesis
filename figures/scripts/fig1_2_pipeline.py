"""Thesis Figure 1.2: end-to-end pipeline overview."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from _style import apply_style, save_pdf, save_png, COLORS

apply_style()

# each box: (label_lines, fill_color, edge_color, width) -- x-positions are computed below,
# programmatically, from these widths + a fixed gap, instead of being hardcoded. Hardcoding
# centers directly was the source of a previous bug (one gap ended up smaller than the rest,
# making that arrow look cramped/misplaced) -- computing them removes that whole bug class,
# including when box widths change (as they do here, since two labels got longer).
box_specs = [
    # NOTE on box widths: this figure is inserted in the thesis at \includegraphics[width=\textwidth]
    # (see scrittura_tesi.md), which rescales the WHOLE image -- text included -- to fill a fixed
    # page width. That means if we make the font bigger AND make the boxes/canvas proportionally
    # wider (as an earlier version of this figure did), the ratio of text size to canvas width is
    # unchanged, so the text ends up the SAME size once printed -- just a bigger picture of small
    # text. To make the printed text bigger, each box is instead wrapped onto more/shorter lines
    # and sized to the width of its single longest word (the one thing that can't be wrapped
    # further) plus a little padding -- so the canvas grows only as much as it structurally has to,
    # not in lockstep with the font, and the text-to-page ratio actually increases.
    (["Coronary", "CT report", "('REFERTO'", "column)"], COLORS["primary_light"], COLORS["primary"], 1.85),
    # "$>$" not a plain ">": cmr10's text-mode (OT1) encoding mis-renders a literal ">" as "¿" --
    # wrapping it in math mode uses Computer Modern's math font instead, which has it correctly.
    ([r"$>$512-token", "truncation", "problem"], COLORS["negative"] + "22", COLORS["negative"], 1.75),
    (["LLM", "summarisation", "(Qwen2.5 /", "Ollama)"], COLORS["secondary_light"], COLORS["secondary"], 2.0),
    (["Tokenisation", "+ BERT-family", "classifier"], COLORS["secondary_light"], COLORS["secondary"], 2.15),
    (["'CORONAROPATIA'", "column", "- prediction (0 / 1)"], COLORS["tertiary_light"], COLORS["tertiary"], 2.85),
]

gap = 0.55
y_center = 1.9
box_h = 1.9  # tall enough for the 4-line boxes at the bigger font size

# walk left to right, placing each box directly after the previous one plus a fixed gap
x_cursor = 0.3
centers = []
for lines, fill, edge, w in box_specs:
    cx = x_cursor + w / 2
    centers.append(cx)
    x_cursor += w + gap

total_width = x_cursor - gap + 0.3
# figure width now derived from total_width (instead of a hardcoded 12.5) so the boxes keep
# the same physical proportions now that they're wider to fit the bigger font -- otherwise a
# fixed canvas width would just squeeze the same boxes into less horizontal space.
fig, ax = plt.subplots(figsize=(total_width, 3.2))
ax.set_xlim(0, total_width)
ax.set_ylim(0, 3.2)
ax.axis("off")

for cx, (lines, fill, edge, w) in zip(centers, box_specs):
    box = FancyBboxPatch(
        (cx - w / 2, y_center - box_h / 2), w, box_h,
        boxstyle="round,pad=0.06,rounding_size=0.08",
        linewidth=1.6, edgecolor=edge, facecolor=fill,
    )
    ax.add_patch(box)
    text = "\n".join(lines)
    ax.text(cx, y_center, text, ha="center", va="center", fontsize=16,
             color=COLORS["neutral"], linespacing=1.35)

# arrows between consecutive boxes -- now safe: every gap between box edges is identical
# by construction (the `gap` variable above), so every arrow is the same length.
for (cx1, (_, _, _, w1)), (cx2, (_, _, _, w2)) in zip(zip(centers, box_specs), zip(centers[1:], box_specs[1:])):
    start = cx1 + w1 / 2 + 0.06
    end = cx2 - w2 / 2 - 0.06
    arrow = FancyArrowPatch((start, y_center), (end, y_center),
                             arrowstyle="-|>", mutation_scale=16,
                             linewidth=1.6, color=COLORS["neutral"])
    ax.add_patch(arrow)

# annotate the truncation box specially: it's the *problem*, not a pipeline stage --
# draw it slightly lower with a dashed connector to make clear it's a complication
# encountered along the way, not a processing step in the main flow
truncation_cx = centers[1]
ax.annotate("", xy=(truncation_cx, y_center - box_h / 2), xytext=(truncation_cx, 0.35),
            arrowprops=dict(arrowstyle="-", linestyle=":", color=COLORS["negative"], linewidth=1.2))
ax.text(truncation_cx, 0.15, "88 / 309 raw reports exceed the limit", ha="center", va="center",
         fontsize=15, color=COLORS["negative"], style="italic")

save_pdf(fig, "fig1_2_pipeline")
save_png(fig, "fig1_2_pipeline")  # PNG copy shown in the README
print("saved fig1_2_pipeline")
