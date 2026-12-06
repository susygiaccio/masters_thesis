"""Thesis Figure 4.8: CLASS_WEIGHT_POWER ablation on mDeBERTa-v3-base -- AUC alone doesn't
reveal the very different failure modes at power=1.0 (degenerate, all-positive predictions) and
power=0.0 (overcorrected, positive-class recall 0.29); only power=0.5 is both high-AUC and
well-calibrated at the raw threshold. The power=1.0 point (AUC 0.7728) is the
"DEGENERATE" mDeBERTa-v3-base row in results/model_results.xlsx."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
import matplotlib as mpl
from _style import apply_style, save_pdf, COLORS

apply_style()
mpl.rcParams.update({"font.size": 13})  # modest bump (was 11) -- affects the y tick labels + AUC/x-axis labels below

# power=0.5 uses mDeBERTa-v3-base's second (fold-column-saving) re-run -- the harmonized number
# also used in Table 4.1, so this bar agrees with it exactly.
power = [0.0, 0.5, 1.0]
auc = [0.763, 0.8675, 0.7728]
labels = [
    "overcorrected:\npositive class recall\nonly 0.29 at raw threshold",
    "well-balanced:\nno Youden rescue\nneeded",
    "degenerate:\npredicts positive for\nall 309 reports",
]

fig, ax = plt.subplots(figsize=(7.6, 4.9))

# Bar chart instead of a line+scatter plot: these three CLASS_WEIGHT_POWER settings are discrete
# configurations tried, not samples along a continuous variable, so a line connecting them implied
# a trend between the points that isn't really there. y-axis floor is AUC=0.5 (chance level) rather
# than 0, since that's the only floor that's actually meaningful for an AUC value.
# ylim top and desc_y raised further (was 1.02/0.94) -- the power=0.5 bar is now tall enough
# (0.8675) that its value label, just above the bar top, was crowding into the description text
# block at the old desc_y.
ax.set_ylim(0.5, 1.1)
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
desc_y = 1.0

# power=0.5 (the thesis default) is the well-behaved run -- colored like a normal "good" bar;
# the other two are failure modes, colored like the "negative/problem" boxes used elsewhere in
# this thesis's figures (e.g. fig1_2's truncation-problem box), so the color itself signals
# "something went wrong here" before the reader even gets to the annotation text.
bar_colors = [COLORS["negative"] + "33", COLORS["primary"], COLORS["negative"] + "33"]
bar_edges = [COLORS["negative"], COLORS["primary"], COLORS["negative"]]
bars = ax.bar(power, auc, width=0.32, color=bar_colors, edgecolor=bar_edges, linewidth=1.6, zorder=3)

for p, a, lab in zip(power, auc, labels):
    ax.text(p, desc_y, lab, ha="center", va="center", fontsize=10.5, color=COLORS["neutral"],
             linespacing=1.3)
    # value label just above each bar's own top, rather than a shared fixed band -- unlike the
    # line plot this replaces, the bar height itself already shows the value, so the label reads
    # naturally as "this bar's number" sitting right on top of it.
    ax.text(p, a + 0.012, f"{a:.4f}", ha="center", va="bottom", fontsize=12.5,
             color=COLORS["neutral"], fontweight="bold")

ax.set_xticks(power)
# each description fully wrapped in its own pair of parentheses (one line each); no quote marks or
# double hyphens, since cmr10 renders a straight " as a closing quote and has no em/en dash glyph
ax.set_xticklabels(["0.0\n(no class weight)", "0.5\n(dampened,\nthesis default)",
                      "1.0\n(full balanced\nweight)"], fontsize=11)
# cmr10 has no underscore glyph in plain text (it renders as a raised dot), so the axis label
# uses mathtext's \_ instead, inside \mathrm so the letters stay upright like the rest of the text
ax.set_xlabel(r"$\mathrm{CLASS\_WEIGHT\_POWER}$", labelpad=8)
ax.set_ylabel("AUC")
# extra left/right margin so the annotation text (wider than the plotted points themselves)
# doesn't get clipped at the axes edges
ax.set_xlim(-0.4, 1.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(COLORS["neutral"])
ax.spines["bottom"].set_color(COLORS["neutral"])
ax.yaxis.grid(True, color=COLORS["neutral_light"], linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(axis="both", length=0)

save_pdf(fig, "fig4_8_class_weight_ablation")
print("saved fig4_8_class_weight_ablation")
