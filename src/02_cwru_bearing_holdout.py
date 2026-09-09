"""
CWRU leave-one-SEVERITY-out  ==  leave-one-BEARING-out
======================================================

CWRU seeded each fault size into a DIFFERENT physical bearing. IR007, IR014 and
IR021 are three separate SKF bearings, not one bearing with a growing defect.
So holding out a fault size is holding out a bearing.

This is the CWRU equivalent of the Paderborn held-out-bearing sweep, and it
tests the same claim inside the dataset the field actually reports on.

TWO IMPORTANT CAVEATS, both printed in the output and both belonging in the
paper:

  1. Bearing identity is CONFOUNDED with fault size. A held-out severity is an
     unseen bearing AND an unseen defect size. The two cannot be separated in
     CWRU. Report the result as an upper bound on what a bearing-level split
     would give, not as a clean bearing effect.

  2. CWRU has ONE healthy bearing pair (files 97-100, four loads). The Normal
     class therefore CANNOT be held out. Whatever split you use, the model has
     already seen that exact bearing. Normal accuracy here is not evidence of
     generalisation and is reported separately.

Protocols, all with the same features and classifiers:

  P0  pooled random          all severities mixed, random split   (the usual)
  P1  leave-one-load-out     from Step 1, for reference
  P2  leave-one-severity-out train on 2 severities, test on the 3rd  <-- new

Run:
    python cwru_severity_holdout.py --data-dir "C:\\...\\CWRU_12k"
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

import importlib.util as _ilu, pathlib as _pl, sys as _sys

def _load(stem, alias):
    """Import a numerically-named sibling module."""
    if alias in _sys.modules:
        return _sys.modules[alias]
    p = _pl.Path(__file__).parent / f"{stem}.py"
    spec = _ilu.spec_from_file_location(alias, p)
    mod = _ilu.module_from_spec(spec)
    _sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod

from sklearn.svm import SVC

s1 = _load("01_cwru_load_holdout", "s1")

SEED = 42
N_REPEATS = 5
SEVERITIES = ["007", "014", "021"]
COARSE = ["N", "IR", "B", "OR"]


def MODELS(seed):
    return {
        "GBM": GradientBoostingClassifier(random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=seed,
                                               n_jobs=-1, class_weight="balanced"),
        "SVM-RBF": SVC(kernel="rbf", C=10, gamma="scale", random_state=seed,
                       class_weight="balanced"),
        "kNN-5": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "LDA": LinearDiscriminantAnalysis(),
    }


def bal_weights(y):
    y = np.asarray(y)
    c, n = np.unique(y, return_counts=True)
    w = {k: len(y) / (len(c) * v) for k, v in zip(c, n)}
    return np.array([w[v] for v in y])


def fit_eval(Xtr, ytr, Xte, yte, seed):
    sc = MinMaxScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    sw = bal_weights(ytr)
    out, preds = {}, {}
    for name, mdl in MODELS(seed).items():
        if name == "GBM":
            mdl.fit(Xtr_s, ytr, sample_weight=sw)
        else:
            mdl.fit(Xtr_s, ytr)
        p = mdl.predict(Xte_s)
        out[name] = balanced_accuracy_score(yte, p)
        preds[name] = p
    return out, preds


def load(data_dir):
    root = Path(data_dir)
    table = s1.discover(root)
    table = table[table.cls.isin(s1.PAPER10)].reset_index(drop=True)
    df, y, loads, src = s1.build(root, table)
    d = df.copy()
    d["fine"] = y                                   # e.g. IR021
    d["cls"] = ["N" if c == "N" else c[:-3] for c in y]   # N / IR / B / OR
    d["sev"] = ["none" if c == "N" else c[-3:] for c in y]
    d["load"] = loads
    d["src"] = src
    return d.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="cwru_severity_results")
    a = ap.parse_args()

    d = load(a.data_dir)
    F = s1.FEATURE_NAMES
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CWRU leave-one-severity-out  ==  leave-one-bearing-out")
    print("=" * 72)
    print(f"\nsegments {len(d)}")
    print("\nbearings (= fine classes) available per coarse class:")
    print(d.groupby("cls")["fine"].nunique().to_string())
    print("\nsegments per fine class:")
    print(d.fine.value_counts().sort_index().to_string())

    n_healthy_bearings = d.loc[d.cls == "N", "src"].nunique()
    print(f"\nCAVEAT 1: the Normal class comes from {n_healthy_bearings} FILES but "
          "ONE physical bearing pair.")
    print("          Normal cannot be held out. Its accuracy below is NOT "
          "evidence of\n          generalisation to an unseen bearing.")
    print("CAVEAT 2: severity is confounded with bearing identity. A held-out "
          "severity is\n          an unseen bearing AND an unseen defect size.")

    rows, cms = [], {}

    # ---- P0 pooled random --------------------------------------------------
    print("\n--- P0  pooled random split (all severities mixed) ---")
    for rep in range(N_REPEATS):
        sss = StratifiedShuffleSplit(1, test_size=0.15, random_state=SEED + rep)
        tr, te = next(sss.split(d, d.cls))
        sc, pr = fit_eval(d.iloc[tr][F], d.iloc[tr].cls.values,
                          d.iloc[te][F], d.iloc[te].cls.values, SEED + rep)
        for m, v in sc.items():
            rows.append({"protocol": "P0 pooled-random", "fold": "random",
                         "model": m, "repeat": rep, "bal_acc": v})
        if rep == 0:
            for m, p in pr.items():
                cms[("P0", m)] = (d.iloc[te].cls.values, p)

    # ---- P1 leave-one-load-out --------------------------------------------
    print("--- P1  leave-one-load-out (same bearings, different load) ---")
    for held in sorted(d.load.unique()):
        te = d.load == held
        sc, pr = fit_eval(d[~te][F], d[~te].cls.values,
                          d[te][F], d[te].cls.values, SEED)
        for m, v in sc.items():
            rows.append({"protocol": "P1 leave-one-load-out",
                         "fold": f"{held}hp", "model": m, "repeat": 0,
                         "bal_acc": v})

    # ---- P2 leave-one-severity-out ----------------------------------------
    print("--- P2  leave-one-severity-out (= unseen bearing) ---")
    perclass = []
    for held in SEVERITIES:
        te = (d.sev == held).values
        # Normal has no severity, so it stays in TRAIN. It is added to the test
        # set too, because the classifier must still emit N as an option, but
        # it is flagged as seen-bearing.
        te_full = te | ((d.cls == "N").values & (d.load % 2 == 0).values)
        tr = ~te & ~te_full
        if len(set(d[tr].cls)) < len(COARSE) or len(set(d[te_full].cls)) < 2:
            print(f"    {held}: cannot form a valid split, skipping")
            continue
        sc, pr = fit_eval(d[tr][F], d[tr].cls.values,
                          d[te_full][F], d[te_full].cls.values, SEED)
        for m, v in sc.items():
            rows.append({"protocol": "P2 leave-one-severity-out",
                         "fold": f"{held} mils", "model": m, "repeat": 0,
                         "bal_acc": v})
        yte = d[te_full].cls.values
        for m, p in pr.items():
            cms[(f"P2_{held}", m)] = (yte, p)
            rep = classification_report(yte, p, output_dict=True, zero_division=0)
            for c in COARSE:
                if c in rep:
                    perclass.append({"held_severity": held, "model": m,
                                     "class": c, "recall": rep[c]["recall"],
                                     "seen_bearing": c == "N"})

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "raw.csv", index=False)

    print("\n" + "=" * 72)
    print("BALANCED ACCURACY by protocol (chance = 0.250 for 4 classes)")
    print("=" * 72)
    piv = res.pivot_table(index="protocol", columns="model", values="bal_acc",
                          aggfunc="mean")
    print(piv.round(4).to_string())
    piv.to_csv(out_dir / "headline.csv")

    print("\n--- P2 by held-out severity ---")
    p2 = res[res.protocol.str.startswith("P2")]
    if len(p2):
        print(p2.pivot_table(index="fold", columns="model", values="bal_acc")
                .round(4).to_string())

    pc = pd.DataFrame(perclass)
    if len(pc):
        print("\n--- P2 per-class recall ---")
        print("(N is marked seen_bearing: the model trained on that same "
              "physical bearing)")
        t = pc.pivot_table(index=["class", "seen_bearing"], columns="model",
                           values="recall", aggfunc="mean")
        print(t.round(3).to_string())
        pc.to_csv(out_dir / "per_class.csv", index=False)

    with open(out_dir / "confusion_matrices.txt", "w") as fh:
        for (k, m), (yt, yp) in cms.items():
            labs = sorted(set(yt) | set(yp))
            fh.write(f"=== {k} | {m} ===\n")
            fh.write(pd.DataFrame(confusion_matrix(yt, yp, labels=labs),
                                  index=labs, columns=labs).to_string())
            fh.write("\n\n")

    json.dump({"n_segments": int(len(d)),
               "headline": piv.round(6).reset_index().to_dict("records")},
              open(out_dir / "summary.json", "w"), indent=2)

    print(f"\noutputs -> {out_dir.resolve()}")
    print("\nREAD: if P0 and P1 are high but P2 collapses toward 0.250, the")
    print("features encode bearing identity, and the same conclusion you drew")
    print("from Paderborn holds inside CWRU itself.")


if __name__ == "__main__":
    main()
