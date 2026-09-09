"""
R3: Do these features encode BEARING IDENTITY?
==============================================

The results so far show classification failing across bearings. That is
consistent with several explanations. This script tests the specific one
directly: if the nine time-domain features encode which bearing produced a
signal, then a classifier trained to predict the BEARING should succeed.

Three tests, increasingly strict:

  A. Bearing ID, all bearings           chance = 1/n_bearings
  B. Bearing ID WITHIN one fault class  chance = 1/n_bearings_in_class
                                        (same fault type, same damage origin,
                                         so fault label carries no information)
  C. Fault ID for comparison            the task the field actually cares about

Test B is the decisive one. Three outer-race bearings with artificial damage
are, as far as the fault label is concerned, identical. Anything above chance
there is bearing-specific information in the features.

SPLIT DISCIPLINE: segments are held out by measurement FILE, never randomly.
Two segments from the same 4-second recording are near-duplicates; a random
split would make this test trivially easy and meaningless.

Run:
    python bearing_identity.py --paderborn-csv paderborn_features.csv
"""

import argparse
import itertools
import json
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="y_pred contains classes")
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

TIME_FEATURES = ["rms", "std", "skew", "kurtosis", "p2p",
                 "crest", "mav", "impulse", "energy"]
META_COLS = {"cls", "origin", "bearing", "file", "condition", "speed",
             "torque", "force", "rep", "rpm"}
SEED = 42


def pick_features(df, explicit=None):
    """Use the named features, else auto-detect: every non-metadata numeric column."""
    if explicit:
        cols = [c.strip() for c in explicit.split(",")]
    elif all(c in df.columns for c in TIME_FEATURES):
        cols = TIME_FEATURES
    else:
        cols = [c for c in df.columns
                if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"features not in csv: {missing}")
    return cols


def grouped_score(X, y, groups, n_splits=5, label=""):
    """Cross-validate holding out whole groups (files). Returns bal-acc list."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    n_groups = len(set(groups))
    if n_groups < 2 or len(set(y)) < 2:
        return None
    n_splits = min(n_splits, n_groups)
    scores = {"RF": [], "LogReg": []}
    gkf = GroupKFold(n_splits=n_splits)
    skipped = 0
    for tr, te in gkf.split(X, y, groups):
        # a fold is only usable if every class is trainable and the test set
        # holds more than one class; otherwise balanced accuracy is degenerate
        if len(set(y[tr])) < len(set(y)) or len(set(y[te])) < 2:
            skipped += 1
            continue
        sc = MinMaxScaler().fit(X.iloc[tr])
        Xtr, Xte = sc.transform(X.iloc[tr]), sc.transform(X.iloc[te])
        for name, mdl in [
            ("RF", RandomForestClassifier(n_estimators=300, random_state=SEED,
                                          n_jobs=-1, class_weight="balanced")),
            ("LogReg", LogisticRegression(max_iter=2000))
        ]:
            mdl.fit(Xtr, y[tr])
            scores[name].append(balanced_accuracy_score(y[te], mdl.predict(Xte)))
    if skipped:
        print(f"    ({skipped} of {n_splits} folds skipped: too few files per "
              f"group for a valid split)")
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in scores.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paderborn-csv", default="paderborn_features.csv")
    ap.add_argument("--out", default="bearing_identity_results.json")
    ap.add_argument("--features", default=None,
                    help="comma-separated feature columns; auto-detected if omitted")
    a = ap.parse_args()

    df = pd.read_csv(a.paderborn_csv)
    FEATURES = pick_features(df, a.features)
    print(f"using {len(FEATURES)} features: {FEATURES}\n")
    need = FEATURES + ["cls", "origin", "bearing", "file"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"csv missing columns: {missing}\n"
                         "Rebuild with the current paderborn_loader.py, which "
                         "records the source file name.")

    print("=" * 74)
    print("Do the nine time-domain features encode BEARING IDENTITY?")
    print("=" * 74)
    print(f"\nsegments {len(df)}   bearings {df.bearing.nunique()}   "
          f"files {df.file.nunique()}")
    print("\nsegments per bearing:")
    print(df.bearing.value_counts().sort_index().to_string())
    print("\nSplits hold out whole measurement files, never random segments.")

    out = {}

    # ---- A. bearing identity across everything ----------------------------
    print("\n" + "-" * 74)
    print("TEST A: predict WHICH BEARING, all bearings pooled")
    print("-" * 74)
    chance_a = 1.0 / df.bearing.nunique()
    r = grouped_score(df[FEATURES], df.bearing, df.file, label="A")
    print(f"chance = {chance_a:.4f}  ({df.bearing.nunique()} bearings)")
    for m, (mu, sd) in r.items():
        print(f"  {m:<8} balanced accuracy {mu:.4f} +/- {sd:.4f}   "
              f"({mu/chance_a:.1f}x chance)")
    out["A_all_bearings"] = {"chance": chance_a, "scores": r}

    # ---- B. bearing identity WITHIN a fault class -------------------------
    print("\n" + "-" * 74)
    print("TEST B: predict WHICH BEARING within one fault class + origin")
    print("        (fault label is constant, so it carries no information)")
    print("-" * 74)
    out["B_within_class"] = {}
    for (cls, origin), sub in df.groupby(["cls", "origin"]):
        nb = sub.bearing.nunique()
        if nb < 2:
            continue
        chance = 1.0 / nb
        r = grouped_score(sub[FEATURES], sub.bearing, sub.file)
        if not r:
            continue
        print(f"\n  {cls} / {origin}  ({nb} bearings: "
              f"{sorted(sub.bearing.unique())})   chance = {chance:.3f}")
        for m, (mu, sd) in r.items():
            print(f"    {m:<8} {mu:.4f} +/- {sd:.4f}   ({mu/chance:.1f}x chance)")
        out["B_within_class"][f"{cls}_{origin}"] = {"chance": chance,
                                                    "n_bearings": nb,
                                                    "scores": r}

    # ---- C. fault identity, leave-one-bearing-per-class-out ---------------
    print("\n" + "-" * 74)
    print("TEST C: predict FAULT CLASS, holding out one bearing PER CLASS")
    print("        (the task the field cares about; every combination run)")
    print("-" * 74)
    out["C_fault_class"] = {}
    for origin, sub in df.groupby("origin"):
        if origin == "healthy" or sub.cls.nunique() < 2:
            continue
        by_cls = {c: sorted(sub.loc[sub.cls == c, "bearing"].unique())
                  for c in sorted(sub.cls.unique())}
        if any(len(v) < 2 for v in by_cls.values()):
            print(f"\n  {origin}: needs >=2 bearings per class, skipping")
            continue
        chance = 1.0 / len(by_cls)
        combos, scores = 0, {"RF": [], "LogReg": []}
        per_combo = []
        for combo in itertools.product(*by_cls.values()):
            te = sub.bearing.isin(combo)
            ytr, yte = sub[~te].cls.values, sub[te].cls.values
            if len(set(ytr)) < len(by_cls) or len(set(yte)) < len(by_cls):
                continue
            sc = MinMaxScaler().fit(sub[~te][FEATURES])
            Xtr, Xte = sc.transform(sub[~te][FEATURES]), sc.transform(sub[te][FEATURES])
            row = {"held_out": ",".join(combo)}
            for name, mdl in [
                ("RF", RandomForestClassifier(n_estimators=300, random_state=SEED,
                                              n_jobs=-1, class_weight="balanced")),
                ("LogReg", LogisticRegression(max_iter=2000))]:
                mdl.fit(Xtr, ytr)
                v = balanced_accuracy_score(yte, mdl.predict(Xte))
                scores[name].append(v)
                row[name] = round(v, 4)
            per_combo.append(row)
            combos += 1
        if not combos:
            continue
        print(f"\n  {origin} damage, {len(by_cls)} classes, {combos} "
              f"held-out combinations   chance = {chance:.3f}")
        for m, v in scores.items():
            print(f"    {m:<8} {np.mean(v):.4f} +/- {np.std(v):.4f}   "
                  f"min {np.min(v):.4f}  max {np.max(v):.4f}   "
                  f"({np.mean(v)/chance:.1f}x chance)")
        print(pd.DataFrame(per_combo).to_string(index=False))
        out["C_fault_class"][origin] = {
            "chance": chance, "n_combinations": combos,
            "scores": {m: (float(np.mean(v)), float(np.std(v)))
                       for m, v in scores.items()},
            "per_combination": per_combo}

    # ---- D. what drives the bearing separation? ---------------------------
    print("\n" + "-" * 74)
    print("TEST D: which features carry bearing identity?")
    print("        (RF importances on the Test B task)")
    print("-" * 74)
    imp_rows = []
    for (cls, origin), sub in df.groupby(["cls", "origin"]):
        if sub.bearing.nunique() < 2:
            continue
        sc = MinMaxScaler().fit(sub[FEATURES])
        mdl = RandomForestClassifier(n_estimators=300, random_state=SEED,
                                     n_jobs=-1, class_weight="balanced")
        mdl.fit(sc.transform(sub[FEATURES]), sub.bearing)
        for f, v in zip(FEATURES, mdl.feature_importances_):
            imp_rows.append({"group": f"{cls}_{origin}", "feature": f,
                             "importance": v})
    if imp_rows:
        imp = pd.DataFrame(imp_rows)
        mean_imp = (imp.groupby("feature")["importance"].mean()
                       .sort_values(ascending=False))
        print("\n  mean importance across groups, highest first:")
        for f, v in mean_imp.items():
            bar = "#" * int(round(v * 100))
            print(f"    {f:<16} {v:.4f}  {bar}")
        top = mean_imp.index[0]
        print(f"\n  top feature: {top} ({mean_imp.iloc[0]:.3f})")
        if top in ("env_rms", "rms", "energy", "std", "p2p", "mav"):
            print("  This is an AMPLITUDE feature. The separation is likely "
                  "per-bearing\n  amplitude scaling from installation, "
                  "clearance or sensor mounting,\n  not fault mechanism. Say "
                  "so explicitly.")
        else:
            print("  This is NOT a simple amplitude feature, so the separation "
                  "is not\n  explained by per-bearing gain alone.")
        imp.to_csv("bearing_identity_importances.csv", index=False)
        out["D_importances"] = mean_imp.round(6).to_dict()

    # ---- verdict -----------------------------------------------------------
    print("\n" + "=" * 74)
    print("HOW TO READ THIS")
    print("=" * 74)
    b_ratios = [s["scores"]["RF"][0] / s["chance"]
                for s in out["B_within_class"].values() if "RF" in s["scores"]]
    c_ratios = [s["scores"]["RF"][0] / s["chance"]
                for s in out["C_fault_class"].values() if "RF" in s["scores"]]
    if b_ratios:
        print(f"Test B (bearing ID within class): mean {np.mean(b_ratios):.1f}x chance")
    if c_ratios:
        print(f"Test C (fault ID across bearings): mean {np.mean(c_ratios):.1f}x chance")
    print()
    print("If B is well above chance while C is near chance, the features carry")
    print("more information about WHICH BEARING than about WHAT IS WRONG. That is")
    print("the claim, measured directly rather than inferred from a failure.")
    print()
    print("If B is also near chance, the bearing-identity explanation is WRONG.")
    print("The features would then be uninformative in both directions, and the")
    print("failure needs a different account. Say so and revise the claim.")

    json.dump(out, open(a.out, "w"), indent=2)
    print(f"\nwritten to {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
