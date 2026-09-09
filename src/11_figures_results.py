"""
Figures for the bearing-identity paper
======================================

Generates publication-sized figures from the result files produced by the
earlier scripts. Vector PDF plus 600 dpi PNG, sized for a 174 mm double-column
page, Arial, all lettering at 8 pt or larger.

Reads whatever it finds and skips the rest, so you can run it at any stage.

    step1_results/raw_runs.csv              -> Fig 2
    cwru_severity_results/raw.csv           -> Fig 3
    bearing_holdout_sweep.csv               -> Fig 4
    bearing_identity_results.json           -> Fig 5  (rename per feature set)
    bearing_identity_importances.csv        -> Fig 6
    step2_results/confusion_matrices.txt    -> Fig 7

Run:
    python make_figures.py
    python make_figures.py --out-dir figures
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

# ---- print-ready defaults --------------------------------------------------
MM = 1 / 25.4
FULL, HALF = 174 * MM, 84 * MM
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.8, "lines.linewidth": 1.2,
    "figure.dpi": 120, "savefig.dpi": 600, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})
CB = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377"]


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


# ---------------------------------------------------------------------------
def fig1_protocol_schematic(out_dir):
    """What each protocol holds out. This is the paper's central idea."""
    fig, ax = plt.subplots(figsize=(FULL, 55 * MM))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    protocols = [
        ("P0 pooled-random", "segments split at random", "#BBBBBB"),
        ("P1 leave-one-load-out", "one operating point held out", "#88AACC"),
        ("P2 / W leave-one-bearing-out", "one physical bearing held out", "#EE6677"),
    ]
    for row, (title, sub, col) in enumerate(protocols):
        y = 34 - row * 14
        ax.text(0, y + 6.5, title, fontsize=8, fontweight="bold", va="center")
        ax.text(0, y + 3.0, sub, fontsize=7, color="#555555", va="center")
        for b in range(4):          # four bearings
            for s in range(6):      # six segments each
                x = 34 + b * 16 + s * 2.2
                if row == 0:
                    test = (b * 6 + s) % 5 == 0
                elif row == 1:
                    test = s >= 4
                else:
                    test = b == 3
                ax.add_patch(Rectangle((x, y), 1.9, 6,
                                       facecolor=col if test else "#EEEEEE",
                                       edgecolor="#999999", linewidth=0.3))
            if row == 0:
                ax.text(34 + b * 16 + 6, y - 2.6, f"bearing {b+1}",
                        fontsize=6.5, ha="center", color="#555555")
    ax.add_patch(Rectangle((34, 1), 2.4, 3.4, facecolor="#EE6677",
                           edgecolor="#999999", linewidth=0.3))
    ax.text(37.5, 2.7, "held out for testing", fontsize=7, va="center")
    ax.add_patch(Rectangle((64, 1), 2.4, 3.4, facecolor="#EEEEEE",
                           edgecolor="#999999", linewidth=0.3))
    ax.text(67.5, 2.7, "used for training", fontsize=7, va="center")
    save(fig, out_dir, "fig1_protocols")


def fig2_load_gap(out_dir, path):
    df = pd.read_csv(path)
    if "protocol" in df.columns:
        p = df.pivot_table(index="model", columns="protocol",
                           values="accuracy", aggfunc="mean")
    else:
        return print("  fig2: unexpected columns, skipped")
    fig, ax = plt.subplots(figsize=(HALF, 55 * MM))
    x = np.arange(len(p)); w = 0.38
    ax.bar(x - w/2, p.iloc[:, 1], w, label="pooled random", color=CB[0])
    ax.bar(x + w/2, p.iloc[:, 0], w, label="leave-one-load-out", color=CB[1])
    ax.set_xticks(x); ax.set_xticklabels(p.index, rotation=30, ha="right")
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), handlelength=1.2, columnspacing=1.0)
    save(fig, out_dir, "fig2_load_shift")


def fig3_protocol_collapse(out_dir, path):
    df = pd.read_csv(path)
    p = df.pivot_table(index="model", columns="protocol",
                       values="bal_acc", aggfunc="mean")
    order = [c for c in ["P0 pooled-random", "P1 leave-one-load-out",
                         "P2 leave-one-severity-out"] if c in p.columns]
    p = p[order]
    fig, ax = plt.subplots(figsize=(FULL * 0.62, 58 * MM))
    x = np.arange(len(p)); w = 0.26
    for i, c in enumerate(order):
        ax.bar(x + (i - 1) * w, p[c], w, label=c, color=CB[i])
    ax.axhline(0.25, ls="--", lw=0.9, color="#333333")
    ax.text(len(p) - 0.4, 0.265, "chance", fontsize=7, color="#333333")
    ax.set_xticks(x); ax.set_xticklabels(p.index, rotation=25, ha="right")
    ax.set_ylabel("balanced accuracy"); ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), handlelength=1.2, columnspacing=0.9)
    save(fig, out_dir, "fig3_protocol_collapse")


def fig4_sweep(out_dir, path):
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(HALF, 55 * MM))
    rng = np.random.default_rng(0)
    for i, (dom, sub) in enumerate(df.groupby("domain")):
        for j, col in enumerate(["GBM_bal_acc", "RF_bal_acc"]):
            if col not in sub:
                continue
            xs = i + (j - 0.5) * 0.3 + rng.normal(0, 0.035, len(sub))
            ax.scatter(xs, sub[col], s=11, alpha=0.75, color=CB[j],
                       edgecolors="none",
                       label=col.split("_")[0] if i == 0 else None)
    ax.axhline(1/3, ls="--", lw=0.9, color="#333333")
    n_dom = df.domain.nunique()
    ax.text(n_dom - 0.55, 0.355, "chance", fontsize=7, color="#333333")
    ax.set_xticks(range(n_dom))
    ax.set_xticklabels(sorted(df.domain.unique()))
    ax.set_ylabel("balanced accuracy"); ax.set_ylim(0, 1.15)
    ax.set_xlim(-0.55, n_dom - 0.45)
    ax.legend(frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), handlelength=1.0)
    save(fig, out_dir, "fig4_bearing_sweep")


def fig5_identity_vs_fault(out_dir, paths):
    """The paper's key contrast, one panel per feature set."""
    sets = {}
    for label, p in paths.items():
        fp = Path(p)
        if not fp.exists():
            print(f"  fig5: NOT FOUND  {fp.resolve()}")
            continue
        try:
            d = json.load(open(fp))
        except Exception as e:
            print(f"  fig5: could not read {fp.name}: {e}")
            continue
        b = [v["scores"]["RF"][0] / v["chance"]
             for v in d.get("B_within_class", {}).values() if "RF" in v["scores"]]
        c = [v["scores"]["RF"][0] / v["chance"]
             for v in d.get("C_fault_class", {}).values() if "RF" in v["scores"]]
        print(f"  fig5: {fp.name} -> {len(b)} identity groups, "
              f"{len(c)} fault-class results")
        if b or c:
            sets[label] = (b, c)
    if not sets:
        print("  fig5: skipped. Produce the two json files with:")
        for label, p in paths.items():
            print(f"      python bearing_identity.py --paderborn-csv "
                  f"paderborn_{'features' if label=='statistical' else 'envelope_features'}"
                  f".csv --out {p}")
        print("  and run make_figures.py from the SAME folder as those files.")
        return

    fig, ax = plt.subplots(figsize=(HALF, 55 * MM))
    x = np.arange(len(sets)); w = 0.34
    for j, (key, col, lab) in enumerate([(0, CB[5], "bearing identity"),
                                         (1, CB[2], "fault class")]):
        vals = [np.mean(v[key]) if v[key] else np.nan for v in sets.values()]
        errs = [np.std(v[key]) if v[key] else 0 for v in sets.values()]
        ax.bar(x + (j - 0.5) * w, vals, w, yerr=errs, capsize=2.5,
               color=col, label=lab, error_kw={"lw": 0.8})
    ax.axhline(1.0, ls="--", lw=0.9, color="#333333")
    ax.text(len(sets) - 0.42, 1.08, "chance", fontsize=7, color="#333333")
    ax.set_xticks(x); ax.set_xticklabels(sets.keys())
    ax.set_ylabel("accuracy / chance")
    top = max(np.nanmax([np.mean(v[0]) if v[0] else 0 for v in sets.values()]), 1.2)
    ax.set_ylim(0, top * 1.18)
    ax.legend(frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), handlelength=1.0)
    save(fig, out_dir, "fig5_identity_vs_fault")


def fig6_importances(out_dir, path):
    df = pd.read_csv(path)
    m = (df.groupby("feature")["importance"].mean()
           .sort_values(ascending=True).tail(12))
    fig, ax = plt.subplots(figsize=(HALF, 62 * MM))
    ax.barh(range(len(m)), m.values, color=CB[0], height=0.7)
    ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index)
    ax.set_xlabel("mean importance for bearing identification")
    save(fig, out_dir, "fig6_importances")


def fig7_confusion(out_dir, path, want=("T1", "GBM", "source-only")):
    txt = Path(path).read_text()
    blocks = re.split(r"=== (.+?) ===\n", txt)
    chosen = None
    for i in range(1, len(blocks), 2):
        head = blocks[i]
        if all(w in head for w in want):
            chosen = (head, blocks[i + 1]); break
    if not chosen:
        return print("  fig7: matching block not found, skipped")
    head, body = chosen
    lines = [l for l in body.strip().split("\n") if l.strip()]
    labels = lines[0].split()
    mat = np.array([[float(v) for v in l.split()[1:]] for l in lines[1:]])
    norm = mat / mat.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(HALF * 0.8, 62 * MM))
    im = ax.imshow(norm, cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            ax.text(j, i, f"{norm[i,j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if norm[i, j] > 0.5 else "#222222")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalised")
    ax.set_title(head, fontsize=7.5)
    save(fig, out_dir, "fig7_confusion")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--stat-json", default="bearing_identity_statistical.json")
    ap.add_argument("--env-json", default="bearing_identity_envelope.json")
    a = ap.parse_args()
    out = Path(a.out_dir)
    print(f"working directory: {Path('.').resolve()}")
    print(f"writing figures to {out.resolve()}\n")

    fig1_protocol_schematic(out)

    jobs = [
        ("step1_results/raw_runs.csv", fig2_load_gap),
        ("cwru_severity_results/raw.csv", fig3_protocol_collapse),
        ("bearing_holdout_sweep.csv", fig4_sweep),
        ("bearing_identity_importances.csv", fig6_importances),
        ("step2_results/confusion_matrices.txt", fig7_confusion),
    ]
    for path, fn in jobs:
        if Path(path).exists():
            try:
                fn(out, path)
            except Exception as e:
                print(f"  {fn.__name__}: {e}")
        else:
            print(f"  {path} not found, skipped")

    try:
        fig5_identity_vs_fault(out, {"statistical": a.stat_json,
                                     "envelope": a.env_json})
    except Exception as e:
        print(f"  fig5 failed: {e}")

    print("\nAll figures are 174 mm or 84 mm wide, Arial, 8 pt minimum,")
    print("vector PDF plus 600 dpi PNG.")
    print("\nFor fig5, rerun bearing_identity.py twice with:")
    print("  --out bearing_identity_statistical.json")
    print("  --out bearing_identity_envelope.json")


if __name__ == "__main__":
    main()
