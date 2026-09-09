"""
Is the Paderborn within-domain collapse systematic, or an unlucky bearing?
=========================================================================

W2 and W3 hold out one random bearing per class. This script instead runs EVERY
possible held-out-bearing combination and reports each one, so you can see
whether the collapse happens for all of them or only some.

It also answers the specific question: does holding out K002 / K004 explain the
Normal-class behaviour, or does N collapse whichever healthy bearing you hold?

Run:
    python check_bearing_holdout.py
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.preprocessing import MinMaxScaler

import argparse

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--paderborn-csv", default="paderborn_features.csv",
                 help="feature CSV produced by 03_ or 04_")
_ap.add_argument("--out", default="bearing_holdout_sweep.csv")
_a = _ap.parse_args()
CSV = Path(_a.paderborn_csv)
if not CSV.exists():
    raise SystemExit(f"not found: {CSV.resolve()}\n"
                     "Run 03_paderborn_features.py first, or pass "
                     "--paderborn-csv")
FEATURES = ["rms", "std", "skew", "kurtosis", "p2p",
            "crest", "mav", "impulse", "energy"]
CLASSES = ["N", "IR", "OR"]
SEED = 42

df = pd.read_csv(CSV)
df = df[df.cls.isin(CLASSES)].copy()

print("bearings per class and origin:")
print(pd.crosstab([df.cls, df.origin], columns="n_bearings",
                  values=df.bearing, aggfunc=lambda s: s.nunique()))
print()


def run_split(sub, held, label):
    """Train on everything except the held-out bearings, test on them."""
    te = sub.bearing.isin(held)
    if te.sum() == 0 or (~te).sum() == 0:
        return None
    ytr, yte = sub[~te].cls.values, sub[te].cls.values
    if len(set(ytr)) < len(CLASSES) or len(set(yte)) < len(CLASSES):
        return None
    sc = MinMaxScaler().fit(sub[~te][FEATURES])
    out = {"domain": label, "held_out": ",".join(sorted(held)),
           "n_train": int((~te).sum()), "n_test": int(te.sum())}
    for name, mdl in [("GBM", GradientBoostingClassifier(random_state=SEED)),
                      ("RF", RandomForestClassifier(n_estimators=200,
                                                    random_state=SEED,
                                                    n_jobs=-1,
                                                    class_weight="balanced"))]:
        mdl.fit(sc.transform(sub[~te][FEATURES]), ytr)
        p = mdl.predict(sc.transform(sub[te][FEATURES]))
        out[f"{name}_bal_acc"] = round(balanced_accuracy_score(yte, p), 4)
        rep = classification_report(yte, p, output_dict=True, zero_division=0)
        for c in CLASSES:
            if c in rep:
                out[f"{name}_recall_{c}"] = round(rep[c]["recall"], 3)
    return out


def sweep(origin_fault, healthy_pool, label):
    """Every combination of one held-out bearing per class."""
    sub_f = df[(df.origin == origin_fault)]
    sub_h = df[(df.origin == "healthy") & (df.bearing.isin(healthy_pool))]
    sub = pd.concat([sub_f, sub_h], ignore_index=True)

    by_class = {c: sorted(sub.loc[sub.cls == c, "bearing"].unique())
                for c in CLASSES}
    print(f"--- {label} ---")
    for c, b in by_class.items():
        print(f"    {c}: {b}")
    if any(len(v) < 2 for v in by_class.values()):
        print("    need >=2 bearings per class; skipping\n")
        return []

    rows = []
    for combo in itertools.product(*[by_class[c] for c in CLASSES]):
        r = run_split(sub, set(combo), label)
        if r:
            rows.append(r)
    return rows


heal = sorted(df.loc[df.origin == "healthy", "bearing"].unique())
half = len(heal) // 2
rows = []
rows += sweep("artificial", heal[:half], "pu_artificial")
rows += sweep("real", heal[half:], "pu_real")

if not rows:
    raise SystemExit("no valid splits; you need >=2 bearings per class per side")

res = pd.DataFrame(rows)
pd.set_option("display.width", 200, "display.max_columns", 30)
print("\n=== every held-out-bearing combination ===")
print(res.to_string(index=False))

print("\n=== summary by domain ===")
print(res.groupby("domain")[["GBM_bal_acc", "RF_bal_acc"]]
        .agg(["mean", "min", "max"]).round(4).to_string())

print("\n=== does the collapse depend on WHICH healthy bearing is held out? ===")
res["held_healthy"] = res.held_out.apply(
    lambda s: [b for b in s.split(",") if b.startswith("K0")][0]
    if any(b.startswith("K0") for b in s.split(",")) else "?")
cols = [c for c in res.columns if c.endswith("_recall_N")]
print(res.groupby(["domain", "held_healthy"])[cols].mean().round(3).to_string())

print("\n=== per-class recall averaged over all combinations ===")
rc = [c for c in res.columns if "_recall_" in c]
print(res.groupby("domain")[rc].mean().round(3).to_string())

res.to_csv(_a.out, index=False)
print(f"\nwritten to {_a.out}")
print("\nREAD THIS: if balanced accuracy is near 0.333 for EVERY combination,")
print("the collapse is systematic and these features encode bearing identity")
print("rather than fault type. If only some combinations collapse, it is a")
print("property of particular bearings and must be reported that way.")
