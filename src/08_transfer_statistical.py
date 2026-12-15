"""
Experiment B, Step 2  -  cross-dataset and artificial-to-real transfer
=====================================================================

Step 1 showed CWRU load shift costs only ~3 percentage points, because 1730 to
1797 rpm is barely a change of operating condition. This step asks what happens
when the shift is real.

Three transfer tasks, hardest last:

  T1  CWRU            -> Paderborn artificial   (rig + sensor + speed shift)
  T2  CWRU            -> Paderborn real         (T1 + real vs seeded damage)
  T3  Paderborn art.  -> Paderborn real         (damage realism ONLY)

T3 is the cleanest experiment in the set: same rig, same sensor, same speeds,
same operating conditions. The only thing that changes is whether the damage
was made artificially (EDM or electric engraver) or grown by accelerated
lifetime testing.

Within-domain baselines are also reported, so every transfer number has an
upper bound to be read against.

CLASSES: N, IR, OR only. Paderborn has no ball-fault bearings, so the CWRU
ball classes are dropped for this step.

SCALING is treated as an experimental variable, not a detail:
  source-only  scaler fitted on source alone. True zero-target-data.
  per-domain   scaler fitted separately on each domain. Needs UNLABELLED
               target data, so it is the cheapest possible adaptation.
The difference between the two is itself a result: it says how much merely
knowing the target's amplitude scale is worth.

USAGE
  python expB_step2.py \
      --cwru-dir "C:\\...\\CWRU_12k" \
      --paderborn-csv paderborn_features.csv
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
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
CLASSES = ["N", "IR", "OR"]
FEATURES = s1.FEATURE_NAMES


BALANCE = "weights"      # "weights" | "undersample" | "none"


def MODELS(seed, balanced=True):
    """Class-weighted where the estimator supports it.

    GBM and kNN have no class_weight parameter, so for those the balance comes
    from sample_weight (GBM) or from undersampling (set BALANCE).
    """
    cw = "balanced" if balanced else None
    return {
        "GBM": GradientBoostingClassifier(random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=seed,
                                               n_jobs=-1, class_weight=cw),
        "SVM-RBF": SVC(kernel="rbf", C=10, gamma="scale", random_state=seed,
                       class_weight=cw),
        "kNN-5": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "LDA": LinearDiscriminantAnalysis(),
    }


def balanced_sample_weight(y):
    """Per-sample weights that equalise class influence. For GBM."""
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    w = {c: len(y) / (len(classes) * n) for c, n in zip(classes, counts)}
    return np.array([w[v] for v in y])


def undersample(df, seed):
    """Cut every class down to the size of the smallest. Deterministic."""
    n = int(df.cls.value_counts().min())
    rng = np.random.default_rng(seed)
    parts = []
    for c in sorted(df.cls.unique()):
        idx = df.index[df.cls == c].to_numpy()
        parts.append(df.loc[rng.choice(idx, n, replace=False)])
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
def load_cwru(cwru_dir):
    """CWRU features, collapsed to N / IR / OR. Ball classes dropped."""
    root = Path(cwru_dir)
    table = s1.discover(root)
    table = table[table.cls.isin(s1.PAPER10)].reset_index(drop=True)
    df, y, loads, src = s1.build(root, table)

    coarse = np.array(["N" if c == "N" else c[:2] for c in y])
    keep = np.isin(coarse, CLASSES)          # drops B007/B014/B021
    out = df[keep].copy()
    out["cls"] = coarse[keep]
    out["load"] = loads[keep]
    out["src"] = src[keep]
    out["domain"] = "cwru"
    return out.reset_index(drop=True)


def load_paderborn(csv):
    df = pd.read_csv(csv)
    missing = [c for c in FEATURES + ["cls", "origin", "bearing"] if c not in df]
    if missing:
        sys.exit(f"paderborn csv missing columns: {missing}")
    df = df[df.cls.isin(CLASSES)].copy()
    df["domain"] = "pu_" + df.origin
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
def evaluate(Xtr, ytr, Xte, yte, seed, scaling):
    """Fit every model on source, score on target. Returns rows + predictions."""
    if scaling == "source-only":
        sc = MinMaxScaler().fit(Xtr)
        Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    elif scaling == "per-domain":
        Xtr_s = MinMaxScaler().fit_transform(Xtr)
        Xte_s = MinMaxScaler().fit_transform(Xte)      # uses unlabelled target
    else:
        raise ValueError(scaling)

    rows, preds = [], {}
    sw = balanced_sample_weight(ytr) if BALANCE == "weights" else None
    for name, mdl in MODELS(seed, balanced=(BALANCE == "weights")).items():
        t0 = time.perf_counter()
        if name == "GBM" and sw is not None:
            mdl.fit(Xtr_s, ytr, sample_weight=sw)
        else:
            mdl.fit(Xtr_s, ytr)
        train_s = time.perf_counter() - t0
        p = mdl.predict(Xte_s)
        rows.append({"model": name, "scaling": scaling,
                     "accuracy": accuracy_score(yte, p),
                     "balanced_accuracy": balanced_accuracy_score(yte, p),
                     "macro_f1": f1_score(yte, p, average="macro", zero_division=0),
                     "train_s": train_s})
        preds[name] = p
    return rows, preds


def chance_level(y):
    return pd.Series(y).value_counts(normalize=True).max()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwru-dir", required=True)
    ap.add_argument("--paderborn-csv", default="paderborn_features.csv")
    ap.add_argument("--out-dir", default="step2_results")
    ap.add_argument("--balance", choices=["weights", "undersample", "none"],
                    default="weights",
                    help="how to handle class imbalance in the SOURCE domain")
    ap.add_argument("--quick", action="store_true", help="GBM only, 1 repeat")
    a = ap.parse_args()

    global N_REPEATS, MODELS, BALANCE
    BALANCE = a.balance
    print(f"class balancing: {BALANCE}")
    if a.quick:
        N_REPEATS = 1
        _o = MODELS
        MODELS = lambda s: {"GBM": _o(s)["GBM"]}
        print("QUICK MODE\n")

    print("loading CWRU ...")
    cw = load_cwru(a.cwru_dir)
    print(f"  {len(cw)} segments  {dict(cw.cls.value_counts())}")
    imb = cw.cls.value_counts()
    print(f"  imbalance ratio {imb.max()/imb.min():.2f}")
    if BALANCE == "undersample":
        cw = undersample(cw, SEED)
        print(f"  after undersampling: {dict(cw.cls.value_counts())}")

    print("loading Paderborn ...")
    pu = load_paderborn(a.paderborn_csv)
    art = pu[pu.origin == "artificial"].reset_index(drop=True)
    real = pu[pu.origin == "real"].reset_index(drop=True)
    heal = pu[pu.origin == "healthy"].reset_index(drop=True)
    print(f"  artificial {len(art)}  real {len(real)}  healthy {len(heal)}")

    # Paderborn fault sets need the healthy class attached to be 3-class tasks.
    # Split healthy bearings so the same healthy bearing never appears on both
    # sides of the artificial-to-real transfer.
    hb = sorted(heal.bearing.unique())
    if len(hb) < 2:
        sys.exit("need at least 2 healthy bearings (K001, K002) for a clean split")
    # Split ALL healthy bearings between the two sides so each side can still
    # hold one out. With 4 healthy bearings each side gets 2, which is what the
    # bearing-level within-domain split needs.
    half = len(hb) // 2
    ha, hr = hb[:half], hb[half:]
    heal_a = heal[heal.bearing.isin(ha)]
    heal_r = heal[heal.bearing.isin(hr)]
    pu_art = pd.concat([art, heal_a], ignore_index=True)
    pu_real = pd.concat([real, heal_r], ignore_index=True)
    print(f"  healthy bearings available: {hb}")
    print(f"  pu_artificial (+{ha}) {len(pu_art)}   "
          f"pu_real (+{hr}) {len(pu_real)}")
    if len(ha) < 2 or len(hr) < 2:
        print("  NOTE: fewer than 2 healthy bearings per side, so the "
              "within-domain\n        baselines will still fall back to a "
              "random split. Add more K0xx bearings.")

    tasks = [
        ("W1 cwru -> cwru (within)",        cw,      cw,      True),
        ("W2 pu_art -> pu_art (within)",    pu_art,  pu_art,  True),
        ("W3 pu_real -> pu_real (within)",  pu_real, pu_real, True),
        ("T1 cwru -> pu_artificial",        cw,      pu_art,  False),
        ("T2 cwru -> pu_real",              cw,      pu_real, False),
        ("T3 pu_artificial -> pu_real",     pu_art,  pu_real, False),
    ]

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    all_rows, cm_store, perclass = [], {}, []

    for label, S, T, within in tasks:
        print(f"\n=== {label} ===")
        print(f"    source {len(S)}  target {len(T)}  "
              f"chance {chance_level(T.cls):.3f}")
        for rep in range(N_REPEATS):
            if within:
                # Honest within-domain baseline: hold out whole files/bearings
                # so no segment from a test bearing is ever seen in training
                # (bearing-level leakage, per Hendriks et al. 2022).
                # Hold out ONE group PER CLASS, so every class stays present on
                # both sides. With 2 bearings per class this is a clean split.
                key = "src" if "src" in S.columns else "bearing"
                rng = np.random.default_rng(SEED + rep)
                held = set()
                for c in sorted(S.cls.unique()):
                    g = sorted(S.loc[S.cls == c, key].unique())
                    if len(g) < 2:
                        continue                       # cannot split this class
                    held.add(str(rng.choice(g)))
                te_mask = S[key].astype(str).isin(held).values
                if te_mask.sum() == 0 or (~te_mask).sum() == 0 or \
                   len(set(S.cls[te_mask])) < len(CLASSES) or \
                   len(set(S.cls[~te_mask])) < len(CLASSES):
                    sss = StratifiedShuffleSplit(1, test_size=0.2,
                                                 random_state=SEED + rep)
                    tr_i, te_i = next(sss.split(S, S.cls))
                    Xtr, ytr = S.iloc[tr_i][FEATURES], S.iloc[tr_i].cls.values
                    Xte, yte = S.iloc[te_i][FEATURES], S.iloc[te_i].cls.values
                    split_note = ("stratified-random FALLBACK -- bearing-level "
                                  "leakage, this baseline is INFLATED and must "
                                  "not be reported as an upper bound")
                else:
                    Xtr, ytr = S[~te_mask][FEATURES], S[~te_mask].cls.values
                    Xte, yte = S[te_mask][FEATURES], S[te_mask].cls.values
                    split_note = f"held-out {key}: {sorted(held)}"
                if rep == 0:
                    print(f"    split: {split_note}")
                    if "FALLBACK" in split_note:
                        n_per = (S.groupby("cls")[key].nunique().to_dict())
                        print(f"    !! groups per class: {n_per} -- need >=2 "
                              f"per class for a clean holdout")
                scalings = ["source-only"]
            else:
                Xtr, ytr = S[FEATURES], S.cls.values
                Xte, yte = T[FEATURES], T.cls.values
                scalings = ["source-only", "per-domain"]

            for sca in scalings:
                rows, preds = evaluate(Xtr, ytr, Xte, yte, SEED + rep, sca)
                for r in rows:
                    r.update({"task": label, "repeat": rep,
                              "n_source": len(Xtr), "n_target": len(Xte),
                              "chance": chance_level(yte)})
                all_rows += rows
                if rep == 0:
                    for mname, p in preds.items():
                        cm_store[(label, mname, sca)] = (yte, p)
                        rep_d = classification_report(yte, p, output_dict=True,
                                                      zero_division=0)
                        for c, v in rep_d.items():
                            if isinstance(v, dict) and c in CLASSES:
                                perclass.append({"task": label, "model": mname,
                                                 "scaling": sca, "class": c,
                                                 "recall": v["recall"],
                                                 "precision": v["precision"],
                                                 "f1": v["f1-score"]})

    res = pd.DataFrame(all_rows)
    res.to_csv(out_dir / "raw_runs.csv", index=False)

    # ---- headline ----------------------------------------------------------
    print("\n" + "=" * 78)
    print("HEADLINE: accuracy by task and model  (mean over "
          f"{N_REPEATS} seeds, source-only scaling)")
    print("=" * 78)
    so = res[res.scaling == "source-only"]
    piv = so.pivot_table(index="task", columns="model", values="accuracy",
                         aggfunc="mean")
    ch = so.groupby("task")["chance"].first()
    piv.insert(0, "chance", ch)
    print(piv.round(4).to_string())
    piv.to_csv(out_dir / "headline.csv")

    print("\n--- BALANCED accuracy (chance = 1/n_classes = "
          f"{1/len(CLASSES):.3f} for every task) ---")
    print("Use this one under imbalance: raw accuracy rewards guessing the "
          "majority class.")
    bpiv = so.pivot_table(index="task", columns="model",
                          values="balanced_accuracy", aggfunc="mean")
    print(bpiv.round(4).to_string())
    bpiv.to_csv(out_dir / "headline_balanced.csv")

    # ---- does knowing the target scale help? -------------------------------
    tr_only = res[res.task.str.startswith("T")]
    if len(tr_only.scaling.unique()) > 1:
        sc = tr_only.pivot_table(index=["task", "model"], columns="scaling",
                                 values="accuracy", aggfunc="mean")
        sc["gain_pp"] = (sc["per-domain"] - sc["source-only"]) * 100
        print("\n--- what does unlabelled target data buy? ---")
        print("(per-domain scaling needs only unlabelled target samples)")
        print(sc.round(4).to_string())
        sc.to_csv(out_dir / "scaling_effect.csv")

    # ---- per class ---------------------------------------------------------
    pc = pd.DataFrame(perclass)
    if len(pc):
        pcs = (pc[pc.scaling == "source-only"]
               .pivot_table(index=["task", "class"], columns="model",
                            values="recall", aggfunc="mean"))
        print("\n--- per-class recall, source-only scaling ---")
        print(pcs.round(3).to_string())
        pc.to_csv(out_dir / "per_class.csv", index=False)

    # ---- where do predictions collapse to? ---------------------------------
    coll = []
    for (task, mname, sca), (yt, yp) in cm_store.items():
        if not task.startswith("T") or sca != "source-only":
            continue
        vc = pd.Series(yp).value_counts(normalize=True)
        # what fraction of TRUE healthy segments get called something else,
        # and what are they called?
        nmask = np.asarray(yt) == "N"
        n_as = pd.Series(np.asarray(yp)[nmask]).value_counts(normalize=True) \
            if nmask.sum() else pd.Series(dtype=float)
        coll.append({"task": task, "model": mname,
                     "top_predicted_class": vc.index[0],
                     "share_of_all_preds": round(float(vc.iloc[0]), 3),
                     "healthy_called_IR": round(float(n_as.get("IR", 0.0)), 3),
                     "healthy_called_OR": round(float(n_as.get("OR", 0.0)), 3),
                     "healthy_called_N": round(float(n_as.get("N", 0.0)), 3)})
    if coll:
        cdf = pd.DataFrame(coll)
        print("\n--- prediction collapse under transfer ---")
        print("(what the model actually outputs, and what happens to healthy "
              "bearings)")
        print(cdf.to_string(index=False))
        cdf.to_csv(out_dir / "collapse.csv", index=False)

    # ---- confusion matrices ------------------------------------------------
    with open(out_dir / "confusion_matrices.txt", "w") as fh:
        for (task, mname, sca), (yt, yp) in cm_store.items():
            cm = confusion_matrix(yt, yp, labels=CLASSES)
            fh.write(f"=== {task} | {mname} | {sca} ===\n")
            fh.write(pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string())
            fh.write("\n\n")

    json.dump({"tasks": [t[0] for t in tasks], "classes": CLASSES,
               "n_repeats": N_REPEATS,
               "headline": piv.round(6).reset_index().to_dict("records")},
              open(out_dir / "summary.json", "w"), indent=2)
    print(f"\nall outputs -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()
