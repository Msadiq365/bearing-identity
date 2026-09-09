"""
Step 2b: cross-dataset transfer on PRECOMPUTED feature CSVs
===========================================================

expB_step2.py reads raw CWRU .mat files and computes statistical features on
the fly. This variant reads two CSVs instead, so the same transfer experiment
can be run on any feature set. Use it to fill the envelope row of Table 7.

    python expB_step2b.py \
        --source cwru_envelope_features.csv \
        --target paderborn_envelope_features.csv

For a like-for-like check of the statistical result:

    python expB_step2b.py \
        --source cwru_statistical_features.csv \
        --target paderborn_features.csv

Both CSVs must share the same feature columns. Anything not in META_COLS and
numeric is treated as a feature, so the two files are matched automatically on
their common columns.

Classes collapse to N / IR / OR, since Paderborn has no ball-fault bearings.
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

SEED = 42
N_REPEATS = 5
BALANCE = "weights"      # "weights" | "undersample" | "none"
CLASSES = ["N", "IR", "OR"]
META = {"cls", "coarse", "origin", "bearing", "file", "condition", "speed",
        "torque", "force", "rep", "rpm", "load"}


def MODELS(seed, balanced=True):
    cw = "balanced" if balanced else None
    return {
        "GBM": GradientBoostingClassifier(random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                               random_state=seed,
                                               class_weight=cw),
        "SVM-RBF": SVC(kernel="rbf", C=10, gamma="scale", random_state=seed,
                       class_weight=cw),
        "kNN-5": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "LDA": LinearDiscriminantAnalysis(),
    }


def undersample(df, seed=SEED):
    """Cut every class in the SOURCE down to the size of the smallest.

    Removes the objection that a rare class is simply being avoided. With the
    CWRU source this takes each fault class down to the healthy count.
    """
    n = int(df.label.value_counts().min())
    rng = np.random.default_rng(seed)
    parts = []
    for c in sorted(df.label.unique()):
        idx = df.index[df.label == c].to_numpy()
        parts.append(df.loc[rng.choice(idx, n, replace=False)])
    return pd.concat(parts, ignore_index=True)


def bal_w(y):
    y = np.asarray(y)
    c, n = np.unique(y, return_counts=True)
    w = {k: len(y) / (len(c) * v) for k, v in zip(c, n)}
    return np.array([w[v] for v in y])


def coarse_labels(df):
    """Map fine labels (IR007, KA01 classes...) onto N / IR / OR."""
    if "coarse" in df.columns:
        s = df["coarse"].astype(str)
    else:
        s = df["cls"].astype(str)
    return s.str.replace(r"\d+$", "", regex=True).str.upper().str[:2] \
            .replace({"N": "N"}).map(lambda v: "N" if v.startswith("N") else v)


def load(path, name):
    df = pd.read_csv(path)
    if "cls" not in df.columns:
        raise SystemExit(f"{name}: no 'cls' column")
    df["label"] = coarse_labels(df)
    df = df[df.label.isin(CLASSES)].reset_index(drop=True)
    feats = sorted(c for c in df.columns
                   if c not in META and c != "label"
                   and pd.api.types.is_numeric_dtype(df[c]))
    print(f"  {name}: {len(df)} segments  {dict(df.label.value_counts())}")
    return df, feats


def evaluate(Xtr, ytr, Xte, yte, seed, scaling):
    if scaling == "source-only":
        sc = MinMaxScaler().fit(Xtr)
        A, B = sc.transform(Xtr), sc.transform(Xte)
    else:
        A = MinMaxScaler().fit_transform(Xtr)
        B = MinMaxScaler().fit_transform(Xte)
    rows, preds = [], {}
    sw = bal_w(ytr) if BALANCE == "weights" else None
    for nm, mdl in MODELS(seed, balanced=(BALANCE == "weights")).items():
        if nm == "GBM" and sw is not None:
            mdl.fit(A, ytr, sample_weight=sw)
        else:
            mdl.fit(A, ytr)
        p = mdl.predict(B)
        rows.append({"model": nm, "scaling": scaling,
                     "balanced_accuracy": balanced_accuracy_score(yte, p)})
        preds[nm] = p
    return rows, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out-dir", default="step2b_results")
    ap.add_argument("--balance", choices=["weights", "undersample", "none"],
                    default="weights",
                    help="how to handle SOURCE class imbalance. undersample "
                         "matches every class to the smallest, which removes "
                         "the 'rare class was avoided' objection entirely")
    a = ap.parse_args()
    global BALANCE
    BALANCE = a.balance

    print(f"class balancing: {BALANCE}")
    print("loading")
    S, fs_s = load(a.source, "source")
    imb = S.label.value_counts()
    print(f"  source imbalance ratio {imb.max()/imb.min():.2f}")
    if BALANCE == "undersample":
        S = undersample(S)
        print(f"  after undersampling: {dict(S.label.value_counts())}")
    T, fs_t = load(a.target, "target")
    feats = [c for c in fs_s if c in fs_t]
    if not feats:
        raise SystemExit("the two files share no feature columns")
    print(f"\n{len(feats)} shared features: {feats}\n")

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows, cms, perclass = [], {}, []

    tasks = [("T all target", T)]
    if "origin" in T.columns:
        for org in ("artificial", "real"):
            sub = T[T.origin.isin([org, "healthy"])]
            if sub.label.nunique() == len(CLASSES):
                tasks.append((f"T target {org}", sub))

    for label, tgt in tasks:
        chance = 1.0 / tgt.label.nunique()
        print(f"=== {label} ===  source {len(S)}  target {len(tgt)}  "
              f"chance {chance:.3f}")
        for rep in range(N_REPEATS):
            for sca in ("source-only", "per-domain"):
                r, p = evaluate(S[feats], S.label.values,
                                tgt[feats], tgt.label.values, SEED + rep, sca)
                for x in r:
                    x.update({"task": label, "repeat": rep, "chance": chance})
                rows += r
                if rep == 0:
                    for m, pp in p.items():
                        cms[(label, m, sca)] = (tgt.label.values, pp)
                        rd = classification_report(tgt.label.values, pp,
                                                   output_dict=True,
                                                   zero_division=0)
                        for c in CLASSES:
                            if c in rd:
                                perclass.append({"task": label, "model": m,
                                                 "scaling": sca, "class": c,
                                                 "recall": rd[c]["recall"]})

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "raw.csv", index=False)

    print("\n" + "=" * 72)
    print(f"BALANCED ACCURACY, source-only scaling (chance = {1/len(CLASSES):.3f})")
    print("=" * 72)
    piv = (res[res.scaling == "source-only"]
           .pivot_table(index="task", columns="model",
                        values="balanced_accuracy", aggfunc="mean"))
    print(piv.round(4).to_string())
    piv.to_csv(out_dir / "headline.csv")

    sc = res.pivot_table(index=["task", "model"], columns="scaling",
                         values="balanced_accuracy", aggfunc="mean")
    if "per-domain" in sc.columns:
        sc["gain_pp"] = (sc["per-domain"] - sc["source-only"]) * 100
        print("\n--- effect of per-domain scaling (needs unlabelled target) ---")
        print(sc.round(4).to_string())
        sc.to_csv(out_dir / "scaling_effect.csv")

    pc = pd.DataFrame(perclass)
    if len(pc):
        print("\n--- per-class recall, source-only ---")
        print(pc[pc.scaling == "source-only"]
              .pivot_table(index=["task", "class"], columns="model",
                           values="recall").round(3).to_string())
        pc.to_csv(out_dir / "per_class.csv", index=False)

    with open(out_dir / "confusion_matrices.txt", "w") as fh:
        for (t, m, s), (yt, yp) in cms.items():
            fh.write(f"=== {t} | {m} | {s} ===\n")
            fh.write(pd.DataFrame(confusion_matrix(yt, yp, labels=CLASSES),
                                  index=CLASSES, columns=CLASSES).to_string())
            fh.write("\n\n")

    json.dump({"source": a.source, "target": a.target, "features": feats,
               "headline": piv.round(6).reset_index().to_dict("records")},
              open(out_dir / "summary.json", "w"), indent=2)
    print(f"\noutputs -> {out_dir.resolve()}")
    print("\nCompare against the statistical-feature numbers in Table 7.")


if __name__ == "__main__":
    main()
