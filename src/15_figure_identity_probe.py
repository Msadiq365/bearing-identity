"""
Figure 4: identity probe against fault probe, and the CNN twin matrix
=====================================================================

(a) For each representation, bearing identification within one fault class
    (identity probe) and fault classification on unseen bearings (fault
    probe), as balanced accuracy divided by chance.
      identity = mean over the five groups of Test B of balanced acc / chance
      fault    = mean of the artificial and real Test C means / 0.5
    Statistical and envelope values: random forest, from 06_bearing_identity.py.
    WDCNN values: mean of 3 seeds, from 14_cnn_identity_probe.py.
(b) WDCNN fault-probe balanced accuracy (amplitude kept, artificial damage)
    for every pair of held-out inner- and outer-race bearings, labelled with
    manufacturer and damage method from docs/paderborn_artificial_damage.csv.

Run from the repository root after scripts 06 and 14:
    python src/15_figure_identity_probe.py
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


def feature_point(path):
    r = json.load(open(path))
    b = r["B_within_class"]
    ident = np.mean([g["scores"]["RF"][0] / g["chance"] for g in b.values()])
    c = r["C_fault_class"]
    fault = np.mean([o["scores"]["RF"][0] / o["chance"] for o in c.values()])
    return ident, fault


def cnn_points(r):
    rows = pd.DataFrame(r["rows"])
    out = {}
    for norm, label in [("global", "CNN, amplitude kept"), ("segment", "CNN, amplitude removed")]:
        b = rows[(rows.test == "B") & (rows.norm == norm)]
        c = rows[(rows.test == "C") & (rows.norm == norm)]
        out[label] = ((b["mean"] / b["chance"]).mean(), (c["mean"] / 0.5).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stat-json", default="bearing_identity_statistical.json")
    ap.add_argument("--env-json", default="bearing_identity_envelope.json")
    ap.add_argument("--cnn-json", default="cnn_identity_results.json")
    ap.add_argument("--damage-csv", default="docs/paderborn_artificial_damage.csv")
    ap.add_argument("--out", default="figures/fig4_identity_probe.png")
    a = ap.parse_args()

    pts = {"Statistical": feature_point(a.stat_json), "Envelope": feature_point(a.env_json)}
    cnn = json.load(open(a.cnn_json))
    pts.update(cnn_points(cnn))
    for k, (i, f) in pts.items():
        print(f"{k:<24} identity {i:.2f}x chance   fault {f:.2f}x chance")

    per = cnn["per_combination"]["C_artificial_global"]
    M = pd.DataFrame({tuple(p["held_out"].split(",")): [p["mean"]] for p in per}).T[0].unstack()
    dmg = pd.read_csv(a.damage_csv).set_index("bearing")
    short = {"electric engraver": "engr.", "EDM": "EDM", "not recorded": "EDM*"}
    lab = lambda b, sep: f"{b}{sep}{dmg.loc[b, 'manufacturer']} {short[dmg.loc[b, 'damage_method']]}"
    diag = np.mean([M.iloc[k, k] for k in range(3)])
    off = (M.values.sum() - np.trace(M.values)) / 6
    print(f"twin pairs mean {diag:.3f}, other pairs mean {off:.3f}")

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400})
    fig = plt.figure(figsize=(7.2, 3.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.8, left=0.2, right=0.86, bottom=0.25, top=0.82)
    ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    reps = list(pts)[::-1]
    y = np.arange(len(reps))
    ident = np.array([pts[r][0] for r in reps]); fault = np.array([pts[r][1] for r in reps])
    ax.axvline(1, color="#6B6B6B", lw=0.8, ls="--", zorder=0)
    ax.text(1.04, -0.5, "chance", color="#6B6B6B", fontsize=7, va="bottom")
    for yi in y:
        ax.plot([fault[yi], ident[yi]], [yi, yi], color="#BBBBBB", lw=1.2, zorder=1)
    ax.scatter(ident, y, marker="o", s=34, color="#1F4E79", zorder=3)
    ax.scatter(fault, y, marker="D", s=30, color="#D98C1F", edgecolor="#7A4A00", lw=0.6, zorder=3)
    top = len(reps) - 1
    ax.annotate("which bearing", (ident[top], top), xytext=(0, 8), textcoords="offset points",
                ha="right", fontsize=8, color="#1F4E79")
    ax.annotate("which fault, unseen bearing", (fault[top], top), xytext=(8, -7),
                textcoords="offset points", ha="left", va="top", fontsize=8, color="#7A4A00")
    ax.set_yticks(y); ax.set_yticklabels(reps)
    ax.set_xlim(0.6, 3.6); ax.set_ylim(-0.6, len(reps) - 0.1)
    ax.set_xlabel("Balanced accuracy / chance level")
    ax.set_title("All four identify the bearing", loc="left")
    ax.text(-0.75, 1.02, "a", transform=ax.transAxes, fontweight="bold", fontsize=10)

    im = bx.imshow(M.values, cmap="RdBu", norm=TwoSlopeNorm(vcenter=0.5, vmin=0, vmax=1))
    for i in range(3):
        for j in range(3):
            v = M.values[i, j]
            bx.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v - 0.5) > 0.3 else "black",
                    fontweight="bold" if i == j else "normal")
        bx.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=1.4))
    bx.set_xticks(range(3)); bx.set_xticklabels([lab(b, "\n").replace(" ", "\n") for b in M.columns])
    bx.set_yticks(range(3)); bx.set_yticklabels([lab(b, "\n") for b in M.index])
    bx.set_xlabel("Held-out outer-race bearing"); bx.set_ylabel("Held-out inner-race bearing")
    bx.tick_params(length=0)
    for s in bx.spines.values():
        s.set_visible(False)
    bx.set_title("CNN reverses the fault unless\nthe twin is also held out", loc="left")
    cax = fig.add_axes([0.895, 0.25, 0.015, 0.57])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1]); cb.set_label("Balanced accuracy")
    bx.text(-0.62, 1.02, "b", transform=bx.transAxes, fontweight="bold", fontsize=10)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
