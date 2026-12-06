"""Chapter 3, Table 3.1: report length before/after summarization, rendered as an image (booktabs-
style: only horizontal rules, no vertical grid lines) since the raw LaTeX tabular wasn't compiling.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
from _style import apply_style, save_pdf, COLORS

apply_style()

col_centers = [1.3, 3.6, 5.1, 6.9, 8.4]  # label, Tok(raw), Words(raw), Tok(sum), Words(sum)

rows = [
    ("Mean",   "416.9", "253.6", "259.1", "146.2"),
    ("Median", "374",   "222",   "251",   "139"),
    ("Min",    "27",    "13",    "39",    "24"),
    ("Max",    "918",   "558",   "512",   "307"),
]

fig, ax = plt.subplots(figsize=(9.2, 3.1))
ax.set_xlim(-0.1, 9.7)
ax.set_ylim(0, 7.2)
ax.axis("off")

neutral = COLORS["neutral"]
y = 6.8

# group headers ("Raw" / "Summarized"), each centered over its two sub-columns. Kept short
# (the exact column names appear one line below, in the Tokens/Words sub-header) since the
# earlier version used the full column names here and they were wide enough to collide.
ax.text((col_centers[1] + col_centers[2]) / 2, y, "Raw", ha="center", fontsize=10.5,
         color=neutral, fontweight="bold")
ax.text((col_centers[3] + col_centers[4]) / 2, y, "Summarized", ha="center",
         fontsize=10.5, color=neutral, fontweight="bold")

# thin rules under each group header, spanning just that group's two columns (a light visual cue
# grouping the sub-columns, common in booktabs-style tables via \cmidrule)
y_grouprule = y - 0.32
ax.plot([col_centers[1] - 0.55, col_centers[2] + 0.55], [y_grouprule, y_grouprule], color=neutral, linewidth=0.8)
ax.plot([col_centers[3] - 0.55, col_centers[4] + 0.55], [y_grouprule, y_grouprule], color=neutral, linewidth=0.8)

y = y_grouprule - 0.35
for cx, label in zip(col_centers, ["", "Tokens", "Words", "Tokens", "Words"]):
    ax.text(cx, y, label, ha="center", fontsize=10, color=neutral, style="italic")

# midrule under the sub-header
y_midrule = y - 0.28
ax.plot([-0.05, 9.15], [y_midrule, y_midrule], color=neutral, linewidth=1.3)

# data rows
y = y_midrule - 0.45
row_h = 0.62
for label, tok_r, wrd_r, tok_s, wrd_s in rows:
    ax.text(0.0, y, label, ha="left", fontsize=10.3, color=neutral)
    for cx, val in zip(col_centers[1:], [tok_r, wrd_r, tok_s, wrd_s]):
        ax.text(cx, y, val, ha="center", fontsize=10.3, color=neutral)
    y -= row_h

# "Exceeding 512 tokens" row: treated as a natural continuation of the same row-to-row spacing
# as the data rows above (y already advanced by exactly one row_h per iteration), rather than the
# previous ad hoc offset that put it closer to the rule above it than every other row sits
# relative to its own rule -- that mismatch is what read as "sitting slightly higher than center".
y_rule2 = y + row_h / 2  # exactly halfway between the Max row above and this row below
ax.plot([-0.05, 9.15], [y_rule2, y_rule2], color=neutral, linewidth=0.8)

ax.text(0.0, y, "Exceeding 512 tokens", ha="left", fontsize=10.3, color=neutral)
ax.text((col_centers[1] + col_centers[2]) / 2, y, "88 / 309 (28.5%)", ha="center", fontsize=10.3, color=COLORS["negative"])
ax.text((col_centers[3] + col_centers[4]) / 2, y, "0 / 309 (0%)", ha="center", fontsize=10.3, color=COLORS["tertiary"])

# top and bottom rules (booktabs \toprule / \bottomrule) -- bottom rule kept the same
# distance below this row as the rule above it, for the same symmetric spacing.
y_top = 6.8 + 0.42
ax.plot([-0.05, 9.15], [y_top, y_top], color=neutral, linewidth=1.5)
y_bottom = y - row_h / 2
ax.plot([-0.05, 9.15], [y_bottom, y_bottom], color=neutral, linewidth=1.5)

ax.set_ylim(y_bottom - 0.2, y_top + 0.25)

save_pdf(fig, "table3_1_report_lengths")
print("saved table3_1_report_lengths")
