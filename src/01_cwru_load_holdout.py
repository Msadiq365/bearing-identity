"""
Experiment B, Step 1  (folder-structure version)
================================================
Expects a tree like:

    CWRU_12k/
        Ball/
        Inner_Race/
        Normal/
        Outer_Race/

Fault type comes from the folder name. Severity and motor load are parsed
from each filename, or from the standard CWRU file numbers if the files are
still named 105.mat, 118.mat and so on.

ALWAYS RUN THE SCAN FIRST
    python expB_step1.py --data-dir "C:\\...\\CWRU_12k" --scan

  It prints every file it found and how it interpreted it. Check the table.
  Anything marked ??? must be fixed before the results mean anything.

THEN
    python expB_step1.py --data-dir "C:\\...\\CWRU_12k"

Two protocols, identical features and classifier:
  A. POOLED-RANDOM       all loads pooled, stratified random split
  B. LEAVE-ONE-LOAD-OUT  train on three loads, test on the fourth
The gap between them is the result.
"""

import argparse
import json
import time
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

WINDOW = 2048          # samples per segment, AFTER resampling to TARGET_FS
TARGET_FS = 12000      # Hz. Every signal is brought to this rate before
                       # segmenting, so all windows span the same physical time.
OVERLAP = 0
SEED = 42
N_REPEATS = 5          # seeds per configuration, for confidence intervals
MAX_SEG_PER_FILE = None  # set an int to cap segments per file (balances classes)

FOLDER_MAP = {
    "ball": "B", "b": "B",
    "inner_race": "IR", "innerrace": "IR", "inner": "IR", "ir": "IR",
    "outer_race": "OR", "outerrace": "OR", "outer": "OR", "or": "OR",
    "normal": "N", "healthy": "N", "baseline": "N",
}

CWRU_IDS = {
    97: ("N", 0), 98: ("N", 1), 99: ("N", 2), 100: ("N", 3),
    105: ("IR007", 0), 106: ("IR007", 1), 107: ("IR007", 2), 108: ("IR007", 3),
    169: ("IR014", 0), 170: ("IR014", 1), 171: ("IR014", 2), 172: ("IR014", 3),
    209: ("IR021", 0), 210: ("IR021", 1), 211: ("IR021", 2), 212: ("IR021", 3),
    3001: ("IR028", 0), 3002: ("IR028", 1), 3003: ("IR028", 2), 3004: ("IR028", 3),
    118: ("B007", 0), 119: ("B007", 1), 120: ("B007", 2), 121: ("B007", 3),
    185: ("B014", 0), 186: ("B014", 1), 187: ("B014", 2), 188: ("B014", 3),
    222: ("B021", 0), 223: ("B021", 1), 224: ("B021", 2), 225: ("B021", 3),
    3005: ("B028", 0), 3006: ("B028", 1), 3007: ("B028", 2), 3008: ("B028", 3),
    130: ("OR007", 0), 131: ("OR007", 1), 132: ("OR007", 2), 133: ("OR007", 3),
    197: ("OR014", 0), 198: ("OR014", 1), 199: ("OR014", 2), 200: ("OR014", 3),
    234: ("OR021", 0), 235: ("OR021", 1), 236: ("OR021", 2), 237: ("OR021", 3),
    144: ("OR007@3", 0), 145: ("OR007@3", 1), 146: ("OR007@3", 2), 147: ("OR007@3", 3),
    156: ("OR007@12", 0), 158: ("OR007@12", 1), 159: ("OR007@12", 2), 160: ("OR007@12", 3),
    246: ("OR021@3", 0), 247: ("OR021@3", 1), 248: ("OR021@3", 2), 249: ("OR021@3", 3),
    258: ("OR021@12", 0), 259: ("OR021@12", 1), 260: ("OR021@12", 2), 261: ("OR021@12", 3),
}


def parse_file(path: Path, root: Path):
    stem = path.stem
    try:
        rel = path.relative_to(root).parts
        folder = rel[0].lower().replace("-", "_").replace(" ", "_") if len(rel) > 1 else ""
    except ValueError:
        folder = ""
    fcode = FOLDER_MAP.get(folder)

    m = re.fullmatch(r"[A-Za-z_]*?(\d{2,4})", stem)
    if m and int(m.group(1)) in CWRU_IDS:
        cls, load = CWRU_IDS[int(m.group(1))]
        return cls, load, "cwru-id"

    ms = re.search(r"0?\.?0?(007|014|021|028)", stem)
    sev = ms.group(1) if ms else None

    load = None
    ml = re.search(r"(?:^|[_\-\s])([0-3])(?:hp|HP)?(?:$|[_\-\s.])", stem)
    if ml:
        load = int(ml.group(1))
    else:
        ml2 = re.search(r"([0-3])\s*hp", stem, re.I)
        if ml2:
            load = int(ml2.group(1))

    if fcode == "N":
        return "N", load, "folder+name"
    if fcode and sev:
        return f"{fcode}{sev}", load, "folder+name"
    if fcode:
        return f"{fcode}???", load, "folder only"
    return "???", load, "unparsed"


# The 10-class scheme used in the published paper:
# 3 fault types x 3 severities + normal. Excludes the 0.028" severity and
# the 3 and 12 o'clock outer-race positions.
PAPER10 = {"N",
           "B007", "B014", "B021",
           "IR007", "IR014", "IR021",
           "OR007", "OR014", "OR021"}


def discover(root: Path):
    rows = []
    for p in sorted(root.rglob("*.mat")):
        cls, load, how = parse_file(p, root)
        rows.append({"file": str(p.relative_to(root)), "cls": cls,
                     "load_hp": load, "parsed_by": how})
    return pd.DataFrame(rows)


# CWRU native sampling rates.
#   Drive-end FAULT files in the 12k set   -> 12 kHz
#   NORMAL BASELINE files (97-100)         -> 48 kHz   <-- easy to miss
# Mixing them without resampling means a 2048-sample normal window spans 43 ms
# while a fault window spans 171 ms. The classifier can then separate Normal
# from faulty on sampling artefacts alone, which is leakage dressed as skill.
NATIVE_FS = {"N": 48000}          # everything else assumed 12 kHz
DEFAULT_FS = 12000


def native_fs_for(cls):
    return NATIVE_FS.get(cls, DEFAULT_FS)


def load_signal(path, native_fs=None, target_fs=TARGET_FS):
    """Load the drive-end channel and resample to target_fs if needed."""
    mat = loadmat(str(path))
    de = [k for k in mat if k.endswith("_DE_time")]
    if not de:
        de = [k for k in mat if not k.startswith("__")]
    if not de:
        raise KeyError(f"no usable channel in {path.name}")
    sig = np.asarray(mat[de[0]]).ravel().astype(np.float64)

    if native_fs and native_fs != target_fs:
        from math import gcd
        g = gcd(int(target_fs), int(native_fs))
        sig = resample_poly(sig, int(target_fs) // g, int(native_fs) // g)
    return sig


def segment(sig, window=WINDOW, overlap=OVERLAP):
    step = window - overlap
    n = 1 + (len(sig) - window) // step if len(sig) >= window else 0
    return np.stack([sig[i * step:i * step + window] for i in range(n)]) if n else np.empty((0, window))


FEATURE_NAMES = ["rms", "std", "skew", "kurtosis", "p2p",
                 "crest", "mav", "impulse", "energy"]


def _skew(x):
    """Fisher-Pearson skewness, matches scipy.stats.skew(bias=True)."""
    d = x - x.mean(axis=1, keepdims=True)
    m2 = np.mean(d ** 2, axis=1)
    m3 = np.mean(d ** 3, axis=1)
    return m3 / np.power(m2, 1.5, where=m2 > 0, out=np.ones_like(m2))


def _kurt(x):
    """Excess kurtosis, matches scipy.stats.kurtosis(fisher=True, bias=True)."""
    d = x - x.mean(axis=1, keepdims=True)
    m2 = np.mean(d ** 2, axis=1)
    m4 = np.mean(d ** 4, axis=1)
    return m4 / np.power(m2, 2, where=m2 > 0, out=np.ones_like(m2)) - 3.0


def features(x):
    rms = np.sqrt(np.mean(x ** 2, axis=1))
    peak = np.max(np.abs(x), axis=1)
    mav = np.mean(np.abs(x), axis=1)
    e = 1e-12
    return np.column_stack([rms, np.std(x, axis=1), _skew(x),
                            _kurt(x), np.ptp(x, axis=1),
                            peak / (rms + e), mav, peak / (mav + e),
                            np.sum(x ** 2, axis=1)])


def build(root, table):
    rows, y, loads, src = [], [], [], []
    for r in table.itertuples():
        if r.cls is None or "?" in str(r.cls) or pd.isna(r.load_hp):
            continue
        segs = segment(load_signal(root / r.file, native_fs=native_fs_for(r.cls)))
        if not len(segs):
            continue
        if MAX_SEG_PER_FILE:
            segs = segs[:MAX_SEG_PER_FILE]   # take the first N, deterministic
        rows.append(features(segs))
        y += [r.cls] * len(segs)
        loads += [int(r.load_hp)] * len(segs)
        src += [r.file] * len(segs)
    if not rows:
        sys.exit("Nothing usable. Run --scan and fix the ??? rows first.")
    return (pd.DataFrame(np.vstack(rows), columns=FEATURE_NAMES),
            np.array(y), np.array(loads), np.array(src))


def checks(df, y, loads):
    print("\n--- leakage checks ---")
    print(f"segments {len(df)}   classes {len(set(y))}   loads {sorted(set(loads))}")
    print(f"ok    all signals resampled to {TARGET_FS} Hz before segmenting")
    print(f"      window {WINDOW} samples = {WINDOW/TARGET_FS*1000:.1f} ms for every class")
    print("ok    non-overlapping windows" if OVERLAP == 0
          else "FAIL  OVERLAP>0 leaks under random splits. Set it to 0.")
    d = int(df.round(9).duplicated().sum())
    print(f"{'ok   ' if d == 0 else 'CHECK'} duplicate feature rows: {d}")
    per = pd.crosstab(y, loads)
    miss = per[(per == 0).any(axis=1)]
    if len(miss):
        print(f"CHECK missing class/load combinations, folds not comparable:\n{miss}")
    else:
        print("ok    every class present at every load")
    c = pd.Series(y).value_counts()
    print(f"      class balance min {c.min()} max {c.max()} ratio {c.max()/c.min():.2f}")


# ---------------------------------------------------------------------------
# Model suite. The claim must hold across classifiers, otherwise the finding
# is about one model being brittle, not about the features.
# ---------------------------------------------------------------------------
def MODELS(seed):
    return {
        "GBM": GradientBoostingClassifier(random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=seed,
                                               n_jobs=-1),
        "SVM-RBF": SVC(kernel="rbf", C=10, gamma="scale", random_state=seed),
        "kNN-5": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "LDA": LinearDiscriminantAnalysis(),
    }


def fit_eval(model, Xtr, ytr, Xte, yte):
    """Fit and evaluate one model. Returns metrics plus timing and predictions."""
    sc = MinMaxScaler().fit(Xtr)                      # fit on train only
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    t0 = time.perf_counter()
    model.fit(Xtr_s, ytr)
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = model.predict(Xte_s)
    infer_ms = (time.perf_counter() - t0) / max(len(Xte_s), 1) * 1000

    return {"accuracy": accuracy_score(yte, pred),
            "macro_f1": f1_score(yte, pred, average="macro"),
            "train_s": train_s,
            "infer_ms_per_sample": infer_ms}, pred


def run_protocols(df, y, loads, out_dir):
    """Both protocols, every model, N_REPEATS seeds. Returns tidy results."""
    rows, per_class_rows, cms = [], [], {}

    # ---- A. pooled random split -------------------------------------------
    print("\n--- A. pooled random split (all loads mixed) ---")
    for rep in range(N_REPEATS):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED + rep)
        tr, te = next(sss.split(df, y))
        for name, mdl in MODELS(SEED + rep).items():
            m, pred = fit_eval(mdl, df.iloc[tr], y[tr], df.iloc[te], y[te])
            rows.append({"protocol": "pooled", "fold": "random", "model": name,
                         "repeat": rep, **m})
            if rep == 0:
                cms[("pooled", name)] = (y[te], pred)

    # ---- B. leave-one-load-out --------------------------------------------
    print("--- B. leave-one-load-out ---")
    for held in sorted(set(loads)):
        te = loads == held
        for rep in range(N_REPEATS):
            for name, mdl in MODELS(SEED + rep).items():
                m, pred = fit_eval(mdl, df[~te], y[~te], df[te], y[te])
                rows.append({"protocol": "lolo", "fold": f"{held}hp", "model": name,
                             "repeat": rep, **m})
                if rep == 0:
                    cms[(f"lolo_{held}hp", name)] = (y[te], pred)
                    rep_dict = classification_report(y[te], pred, output_dict=True,
                                                     zero_division=0)
                    for cls, v in rep_dict.items():
                        if isinstance(v, dict) and cls not in ("macro avg", "weighted avg"):
                            per_class_rows.append({"held_out_load": held, "model": name,
                                                   "class": cls, "recall": v["recall"],
                                                   "precision": v["precision"],
                                                   "f1": v["f1-score"],
                                                   "support": v["support"]})
    return pd.DataFrame(rows), pd.DataFrame(per_class_rows), cms


def summarise(res, per_class, cms, y, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- headline table ----------------------------------------------------
    g = (res.groupby(["model", "protocol"])["accuracy"]
            .agg(["mean", "std"]).unstack())
    tbl = pd.DataFrame({
        "pooled_mean": g[("mean", "pooled")], "pooled_sd": g[("std", "pooled")],
        "lolo_mean": g[("mean", "lolo")], "lolo_sd": g[("std", "lolo")]})
    tbl["gap_pp"] = (tbl.pooled_mean - tbl.lolo_mean) * 100
    tbl = tbl.sort_values("gap_pp", ascending=False)
    print("\n" + "=" * 74)
    print("HEADLINE: accuracy by model and protocol  (mean +/- sd over "
          f"{N_REPEATS} seeds)")
    print("=" * 74)
    print(tbl.round(4).to_string())
    print(f"\nmean gap across models: {tbl.gap_pp.mean():.1f} percentage points")
    if tbl.gap_pp.min() < 2:
        print("NOTE: at least one model shows almost no gap. Check the leakage\n"
              "      section above before interpreting this.")
    tbl.to_csv(out_dir / "headline_by_model.csv")

    # ---- per fold ----------------------------------------------------------
    fold = (res[res.protocol == "lolo"]
            .groupby(["fold", "model"])["accuracy"].agg(["mean", "std"]).round(4))
    print("\n--- leave-one-load-out, by held-out load ---")
    print(fold.to_string())
    fold.to_csv(out_dir / "by_fold.csv")

    # ---- per class: which faults fail first --------------------------------
    if len(per_class):
        pc = (per_class.groupby("class")["recall"].agg(["mean", "std"])
                       .sort_values("mean"))
        print("\n--- per-class recall under load shift, worst first ---")
        print("(this is the mechanism question: does the ordering follow the physics?)")
        print(pc.round(4).to_string())
        per_class.to_csv(out_dir / "per_class_full.csv", index=False)
        pc.to_csv(out_dir / "per_class_summary.csv")

    # ---- cost --------------------------------------------------------------
    cost = res.groupby("model")[["train_s", "infer_ms_per_sample"]].mean().round(4)
    print("\n--- computational cost (mean over all runs) ---")
    print(cost.to_string())
    cost.to_csv(out_dir / "cost.csv")

    # ---- confusion matrices ------------------------------------------------
    labels = sorted(set(y))
    with open(out_dir / "confusion_matrices.txt", "w") as fh:
        for key, (yt, yp) in cms.items():
            cm = confusion_matrix(yt, yp, labels=labels)
            fh.write(f"=== {key[0]} / {key[1]} ===\n")
            fh.write(pd.DataFrame(cm, index=labels, columns=labels).to_string())
            fh.write("\n\n")
    print(f"\nconfusion matrices -> {out_dir/'confusion_matrices.txt'}")
    return tbl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--class-set", choices=["paper10", "all"], default="paper10",
                    help="paper10 reproduces the published 10-class scheme; "
                         "all uses every class found, including 0.028 in. and "
                         "the 3/12 o'clock outer-race positions")
    ap.add_argument("--out-dir", default="step1_results")
    ap.add_argument("--cap-per-file", type=int, default=None,
                    help="cap segments taken from each file, to balance classes")
    ap.add_argument("--quick", action="store_true",
                    help="GBM only, 1 repeat. For a fast smoke test.")
    a = ap.parse_args()
    root = Path(a.data_dir)
    if not root.exists():
        sys.exit(f"not found: {root}")

    table = discover(root)
    if table.empty:
        sys.exit(f"no .mat files under {root}")

    if a.class_set == "paper10":
        keep = table.cls.isin(PAPER10)
        dropped = sorted(set(table.loc[~keep, "cls"]))
        if dropped:
            print(f"class-set=paper10: excluding {len(dropped)} class(es): {dropped}")
            print("   use --class-set all to include them\n")
        table = table[keep].reset_index(drop=True)

    if a.scan:
        pd.set_option("display.max_rows", 500)
        pd.set_option("display.width", 160)
        print(table.to_string(index=False))
        bad = table[table.cls.astype(str).str.contains(r"\?") | table.load_hp.isna()]
        print(f"\n{len(table)} files found, {len(bad)} need attention")
        if len(bad):
            print("\nCould not parse:")
            print(bad.to_string(index=False))
        return

    if a.cap_per_file:
        global MAX_SEG_PER_FILE
        MAX_SEG_PER_FILE = a.cap_per_file
        print(f"capping at {a.cap_per_file} segments per file\n")

    if a.quick:
        global N_REPEATS, MODELS
        N_REPEATS = 1
        _orig = MODELS
        MODELS = lambda s: {"GBM": _orig(s)["GBM"]}
        print("QUICK MODE: GBM only, 1 repeat\n")

    df, y, loads, src = build(root, table)
    checks(df, y, loads)

    out_dir = Path(a.out_dir)
    res, per_class, cms = run_protocols(df, y, loads, out_dir)
    tbl = summarise(res, per_class, cms, y, out_dir)

    res.to_csv(out_dir / "raw_runs.csv", index=False)
    json.dump({"class_set": a.class_set, "classes": sorted(set(y)),
               "n_segments": int(len(df)), "window": WINDOW, "overlap": OVERLAP,
               "n_repeats": N_REPEATS,
               "mean_gap_pp": float(tbl.gap_pp.mean()),
               "per_model": tbl.round(6).reset_index().to_dict("records")},
              open(out_dir / "summary.json", "w"), indent=2)
    print(f"\nall outputs -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()
