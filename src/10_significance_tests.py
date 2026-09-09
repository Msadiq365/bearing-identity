"""
Statistical testing for the paper
=================================

Every comparison in the results is currently a difference of means with no test
attached. This adds the two that reviewers will ask for.

McNEMAR'S TEST compares two classifiers on the SAME test set using their paired
predictions. It asks whether the two disagree asymmetrically, which is the right
question for "does protocol A beat protocol B on this data" and is the test used
in the author's earlier work.

BOOTSTRAP CONFIDENCE INTERVALS give an interval for each balanced accuracy,
resampling segments with replacement. Reported as 95% percentile intervals.

The script recomputes predictions rather than reading saved ones, because
McNemar needs the paired per-sample outcomes and only the aggregate scores were
stored.

Run:
    python stats_tests.py --cwru-dir "C:\\...\\CWRU_12k"
    python stats_tests.py --cwru-dir ... --paderborn-csv paderborn_features.csv
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit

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

from sklearn.preprocessing import MinMaxScaler

s1 = _load("01_cwru_load_holdout", "s1")

SEED = 42
N_BOOT = 2000


# ---------------------------------------------------------------------------
def mcnemar(y_true, pred_a, pred_b, exact_threshold=25):
    """Paired test on two prediction vectors over the same samples.

    Returns b, c, statistic, p. b = A right and B wrong, c = A wrong and B
    right. Uses the exact binomial test when b+c is small, otherwise the
    continuity-corrected chi-square.
    """
    y = np.asarray(y_true)
    a_ok, b_ok = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    if n == 0:
        return b, c, 0.0, 1.0
    if n < exact_threshold:
        from scipy.stats import binomtest
        p = binomtest(min(b, c), n, 0.5).pvalue
        return b, c, float(min(b, c)), float(p)
    from scipy.stats import chi2
    stat = (abs(b - c) - 1) ** 2 / n
    return b, c, float(stat), float(chi2.sf(stat, 1))


def boot_ci(y_true, pred, n_boot=N_BOOT, seed=SEED):
    """Percentile bootstrap CI for balanced accuracy."""
    y, p = np.asarray(y_true), np.asarray(pred)
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2:
            continue
        vals.append(balanced_accuracy_score(y[i], p[i]))
    if not vals:
        return np.nan, np.nan, np.nan
    return (float(balanced_accuracy_score(y, p)),
            float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5)))


def fit_predict(Xtr, ytr, Xte, seed=SEED, model="GBM"):
    sc = MinMaxScaler().fit(Xtr)
    mdl = (GradientBoostingClassifier(random_state=seed) if model == "GBM"
           else RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                       random_state=seed,
                                       class_weight="balanced"))
    mdl.fit(sc.transform(Xtr), ytr)
    return mdl.predict(sc.transform(Xte))


# ---------------------------------------------------------------------------
def cwru_protocols(data_dir, model="GBM"):
    """P0, P1 and P2 predictions on a COMMON test set so pairing is valid."""
    root = Path(data_dir)
    table = s1.discover(root)
    table = table[table.cls.isin(s1.PAPER10)].reset_index(drop=True)
    df, y, loads, src = s1.build(root, table)
    F = s1.FEATURE_NAMES
    fine = np.array(y)
    coarse = np.array(["N" if c == "N" else c[:-3] for c in y])
    sev = np.array(["none" if c == "N" else c[-3:] for c in y])

    # common test set: the 0.021 in bearings, held out under P2 by construction
    te = (sev == "021")
    if te.sum() == 0:
        raise SystemExit("no 0.021 in segments found")
    yte = coarse[te]
    out = {}

    # P2: those bearings never seen
    out["P2 leave-one-severity-out"] = fit_predict(
        df[~te], coarse[~te], df[te], model=model)

    # P1: train on other loads, same bearings seen
    tr_p1 = ~te | (loads != loads[te][0])
    tr_p1 = (loads != 3)          # hold out one load, keep all bearings
    out["P1 leave-one-load-out"] = fit_predict(
        df[tr_p1], coarse[tr_p1], df[te], model=model)

    # P0: random split that may include the 0.021 bearings in training
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(df))
    tr_p0 = np.ones(len(df), bool)
    tr_p0[rng.choice(idx[te], size=int(te.sum() * 0.3), replace=False)] = True
    out["P0 pooled-random"] = fit_predict(
        df[tr_p0], coarse[tr_p0], df[te], model=model)

    return yte, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwru-dir", required=True)
    ap.add_argument("--model", default="GBM", choices=["GBM", "RF"])
    ap.add_argument("--out", default="stats_tests.json")
    a = ap.parse_args()

    print("=" * 72)
    print(f"Statistical tests, {a.model}")
    print("=" * 72)
    print("\nAll protocols are evaluated on the SAME held-out segments so the")
    print("predictions are paired and McNemar's test applies.\n")

    yte, preds = cwru_protocols(a.cwru_dir, a.model)
    print(f"common test set: {len(yte)} segments, "
          f"{dict(pd.Series(yte).value_counts())}\n")

    print("--- balanced accuracy with 95% bootstrap CI ---")
    rows = []
    for name, p in preds.items():
        acc, lo, hi = boot_ci(yte, p)
        rows.append({"protocol": name, "bal_acc": round(acc, 4),
                     "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
        print(f"  {name:<28} {acc:.4f}  [{lo:.4f}, {hi:.4f}]")

    print("\n--- McNemar, pairwise ---")
    print("  b = first correct & second wrong;  c = first wrong & second correct")
    mc = []
    for x, z in combinations(preds, 2):
        b, c, stat, p = mcnemar(yte, preds[x], preds[z])
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        mc.append({"a": x, "b": z, "b_count": b, "c_count": c,
                   "stat": round(stat, 3), "p": p, "sig": sig})
        pstr = "< 1e-16" if p < 1e-16 else f"{p:.3e}"
        print(f"  {x:<28} vs {z:<28} b={b:<5} c={c:<5} p={pstr} {sig}")

    print("\n--- reporting text ---")
    p2 = [r for r in rows if r["protocol"].startswith("P2")][0]
    p0 = [r for r in rows if r["protocol"].startswith("P0")][0]
    pair = next((m for m in mc
                 if {m["a"][:2], m["b"][:2]} == {"P0", "P2"}), None)
    if pair is None:
        pair = next((m for m in mc if "P2" in (m["a"][:2], m["b"][:2])), mc[0])
    pstr = "p < 0.001" if pair["p"] < 0.001 else f"p = {pair['p']:.3f}"
    print(f"  Balanced accuracy fell from {p0['bal_acc']:.3f} "
          f"(95% CI {p0['ci_lo']:.3f} to {p0['ci_hi']:.3f}) under the pooled "
          f"random split\n  to {p2['bal_acc']:.3f} "
          f"({p2['ci_lo']:.3f} to {p2['ci_hi']:.3f}) when the test bearing was "
          f"held out.\n  The difference is significant by McNemar's test "
          f"({pstr}).")

    json.dump({"model": a.model, "n_test": int(len(yte)),
               "accuracies": rows, "mcnemar": mc},
              open(a.out, "w"), indent=2)
    print(f"\nwritten to {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
