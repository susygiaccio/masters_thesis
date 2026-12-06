"""
Shared visual style for all thesis figures, so they read as one consistent set rather than
seven separately-styled images. Import apply_style() at the top of every figure script.

Palette: one muted academic blue (primary / "input & data"), one warm amber (secondary /
"process & model"), one muted teal (tertiary / "output", used sparingly), plus neutral grays
for boxes, borders and body text. Kept deliberately restrained -- a thesis figure should read
clearly on a printed/greyscale page, not look like a slide deck.
"""
import os
import matplotlib.pyplot as plt
import matplotlib as mpl

# Colors, reused by name across every figure script so a "process" box is always the same
# color everywhere in the thesis, etc.
COLORS = {
    "primary": "#2E5C8A",       # muted academic blue -- data / input
    "primary_light": "#DCE7F2", # light fill version of primary, for boxes
    "secondary": "#C1732A",     # warm amber -- process / model / transformation
    "secondary_light": "#F3E1CC",
    "tertiary": "#3F7A6B",      # muted teal -- output / result (used sparingly)
    "tertiary_light": "#DBEBE6",
    "neutral": "#4A4A4A",       # body text, arrows, borders
    "neutral_light": "#E8E8E8", # light gray fill (neutral boxes)
    "negative": "#B5484D",      # reserved for the class-imbalance "negative class" bar only
    "background": "#FFFFFF",
}

FONT_FAMILY = "serif"  # clean, ships with matplotlib everywhere, no LaTeX dependency needed


def apply_style():
    mpl.rcParams.update({
        "font.family": FONT_FAMILY,
        # "cmr10", not "Computer Modern": matplotlib bundles the actual Computer Modern font
        # files but registers them under this internal name -- "Computer Modern" as a literal
        # string isn't recognized and silently falls back to the default (DejaVu Serif) instead,
        # so this exact name is what makes the LaTeX-matching font actually take effect.
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",           # Ensure math equations match the text
        "axes.formatter.use_mathtext": True,  # cmr10 pairs with this for numeric axis tick labels
        "font.size": 11,
        "axes.edgecolor": COLORS["neutral"],
        "axes.labelcolor": COLORS["neutral"],
        "text.color": COLORS["neutral"],
        "xtick.color": COLORS["neutral"],
        "ytick.color": COLORS["neutral"],
        "axes.linewidth": 1.0,
        "figure.facecolor": COLORS["background"],
        "savefig.facecolor": COLORS["background"],
        "savefig.dpi": 300,
        "pdf.fonttype": 42,  # embed fonts as real text, not paths -- keeps PDF text selectable/small
    })


# Finished figures go in figures/pdf/, a sibling of this scripts/ folder. The path is built from
# this file's own location, so the scripts work no matter which folder you run them from.
PDF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pdf")


def save_pdf(fig, name, pad_inches=0.15):
    """Save a figure as a LaTeX-ready vector PDF: figures/pdf/<name>.pdf.

    pad_inches controls the blank margin left around the figure content when it's cropped to
    size (bbox_inches="tight" crops right up to the drawn content, e.g. title text, otherwise) --
    bumped above the 0.15 default on a per-figure basis for figures that need more breathing
    room, e.g. above a title sitting right at the top edge.
    """
    os.makedirs(PDF_DIR, exist_ok=True)
    fig.savefig(os.path.join(PDF_DIR, f"{name}.pdf"), bbox_inches="tight", pad_inches=pad_inches)


# A few figures also get a PNG copy, only so the README can show them: GitHub displays PNG images
# inside a page but can't do that with PDFs. These go in figures/png/, next to figures/pdf/.
PNG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "png")


def save_png(fig, name, pad_inches=0.15, dpi=200):
    """Save a raster PNG copy of a figure for the README: figures/png/<name>.png.

    dpi (dots per inch) sets the resolution: 200 is sharp on screen while keeping the file small.
    """
    os.makedirs(PNG_DIR, exist_ok=True)
    fig.savefig(os.path.join(PNG_DIR, f"{name}.png"), dpi=dpi, bbox_inches="tight",
                pad_inches=pad_inches)
