"""
Graphical abstract, Elsevier specification
==========================================

MSSP requires a single image, no multi-panel composites, minimum 531 x 1328
pixels (height x width), readable at 5 x 13 cm on a 96 dpi screen. This script
produces it at 4x that size for print safety, plus a vector PDF.

The message, in one line: the same features that cannot tell you what is wrong
with a bearing can tell you almost perfectly which bearing it is.

Run:
    python graphical_abstract.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

# Elsevier: 1328 x 531 px minimum. 4x for print headroom.
W_PX, H_PX, SCALE = 1328, 531, 4
DPI = 200
FIGW, FIGH = W_PX * SCALE / DPI, H_PX * SCALE / DPI

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})

BLUE, RED, GREY, DARK = "#4477AA", "#CC3311", "#BBBBBB", "#222222"
GREEN = "#228833"

import argparse


def main():
    fig = plt.figure(figsize=(FIGW, FIGH))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
    ax.axis("off")

    FS = 15 * SCALE / 4     # base font scale


    def txt(x, y, s, size=FS, **kw):
        ax.text(x, y, s, fontsize=size, **kw)


    # ---------------------------------------------------------------- title
    txt(50, 37.2, "What do vibration features actually encode?",
        size=FS * 1.5, ha="center", va="center", fontweight="bold", color=DARK)

    # ---------------------------------------------------------------- left: protocols
    txt(16, 32.5, "Standard evaluation", size=FS * 1.05, ha="center",
        fontweight="bold", color=DARK)

    for row, (label, held, col) in enumerate([
            ("random split", "some segments", GREY),
            ("leave-one-load-out", "one operating point", BLUE)]):
        y = 27.5 - row * 5.2
        txt(2, y + 2.3, label, size=FS * 0.9, color=DARK)
        for b in range(3):
            for s in range(5):
                x = 3.2 + b * 8.4 + s * 1.55
                test = (s == 4) if row else ((b * 5 + s) % 4 == 0)
                ax.add_patch(Rectangle((x, y), 1.35, 1.9,
                                       facecolor=col if test else "#F0F0F0",
                                       edgecolor="#999999", lw=0.6 * SCALE / 4))
    txt(16, 16.4, "the same bearing appears in\ntraining and in test",
        size=FS * 0.88, ha="center", va="top", color=RED, style="italic")

    txt(16, 11.0, "reported accuracy", size=FS * 0.9, ha="center", color=DARK)
    txt(16, 7.6, "0.98 – 1.00", size=FS * 1.9, ha="center",
        fontweight="bold", color=DARK)

    # ---------------------------------------------------------------- divider
    ax.plot([33, 33], [4, 33], color="#DDDDDD", lw=1.2 * SCALE / 4)

    # ---------------------------------------------------------------- middle: the test
    txt(50, 32.5, "Hold out the bearing", size=FS * 1.05, ha="center",
        fontweight="bold", color=DARK)

    for b in range(3):
        for s in range(5):
            x = 37.5 + b * 8.4 + s * 1.55
            ax.add_patch(Rectangle((x, 24.5), 1.35, 1.9,
                                   facecolor=RED if b == 2 else "#F0F0F0",
                                   edgecolor="#999999", lw=0.6 * SCALE / 4))
    txt(41.7, 23.2, "bearing 1", size=FS * 0.72, ha="center", color="#666666")
    txt(50.1, 23.2, "bearing 2", size=FS * 0.72, ha="center", color="#666666")
    txt(58.5, 23.2, "bearing 3", size=FS * 0.72, ha="center", color=RED)

    txt(50, 20.2, "one physical bearing never seen\nin training",
        size=FS * 0.88, ha="center", va="top", color=DARK, style="italic")

    ax.add_patch(FancyArrowPatch((50, 16.0), (50, 13.2),
                                 arrowstyle="-|>", mutation_scale=16 * SCALE / 4,
                                 color=DARK, lw=1.4 * SCALE / 4))

    txt(50, 11.0, "accuracy", size=FS * 0.9, ha="center", color=DARK)
    txt(50, 7.6, "0.55", size=FS * 1.9, ha="center", fontweight="bold", color=RED)
    txt(50, 4.4, "chance = 0.25", size=FS * 0.82, ha="center", color="#666666")

    # ---------------------------------------------------------------- divider
    ax.plot([67, 67], [4, 33], color="#DDDDDD", lw=1.2 * SCALE / 4)

    # ---------------------------------------------------------------- right: the finding
    txt(84, 32.5, "The same features identify the", size=FS * 1.05, ha="center",
        fontweight="bold", color=DARK)
    txt(84, 30.4, "bearing, not the fault", size=FS * 1.05, ha="center",
        fontweight="bold", color=DARK)

    bx, bw = 71.5, 9.0
    bars = [("which bearing\nproduced it", 3.2, GREEN),
            ("what is wrong\nwith it", 1.15, RED)]
    base, hmax = 10.5, 14.0
    for i, (lab, val, col) in enumerate(bars):
        x = bx + i * 12.5
        h = (val / 3.4) * hmax
        ax.add_patch(Rectangle((x, base), bw, h, facecolor=col,
                               edgecolor="none"))
        txt(x + bw / 2, base + h + 1.4, f"{val:.1f}\u00d7", size=FS * 1.35,
            ha="center", fontweight="bold", color=col)
        txt(x + bw / 2, base - 1.2, lab, size=FS * 0.85, ha="center",
            va="top", color=DARK)

    ax.plot([bx - 1.0, bx + bw + 12.5 + 1.0], [base] * 2,
            lw=1.0 * SCALE / 4, color="#888888")
    ax.plot([bx - 1.0, bx + bw + 12.5 + 1.0],
            [base + (1 / 3.4) * hmax] * 2, ls="--", lw=1.1 * SCALE / 4, color=DARK)
    txt(bx + bw + 12.5 + 0.6, base + (1 / 3.4) * hmax + 0.9, "chance",
        size=FS * 0.8, va="bottom", ha="right", color=DARK)

    txt(84, 5.6, "accuracy relative to chance, held-out bearings",
        size=FS * 0.82, ha="center", color="#666666")

    out = Path("figures")
    out.mkdir(exist_ok=True)
    fig.savefig(out / "graphical_abstract.png", facecolor="white")
    fig.savefig(out / "graphical_abstract.pdf", facecolor="white")
    plt.close(fig)

    from PIL import Image
    im = Image.open(out / "graphical_abstract.png")
    print(f"written {out/'graphical_abstract.png'}  {im.size[0]} x {im.size[1]} px")
    print(f"Elsevier minimum is 1328 x 531. "
          f"{'OK' if im.size[0] >= 1328 and im.size[1] >= 531 else 'TOO SMALL'}")
    print("Also written as vector PDF.")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
