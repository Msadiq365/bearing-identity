"""
Diagnostic: find the 236 duplicate feature rows flagged by the leakage check.

Put this file in the same folder as expB_step1.py, then run:

    python check_duplicates.py

If duplicated segments end up in both train and test under the pooled random
split, the pooled accuracy is inflated and the reported gap is too small.
This tells you which class, which load and which file they came from.
"""

from pathlib import Path

import numpy as np
import pandas as pd

m = _load("01_cwru_load_holdout", "m")

DATA_DIR = Path(
    r"C:\Users\FUTB\Desktop\CWRU_Bearing_Data\CWRU_12k_Drive_End_Data\CWRU_12k"
)

# ---------------------------------------------------------------------------
table = m.discover(DATA_DIR)
table = table[table.cls.isin(m.PAPER10)].reset_index(drop=True)
df, y, loads, src = m.build(DATA_DIR, table)

print(f"segments {len(df)}   classes {len(set(y))}")

dup_mask = df.round(9).duplicated(keep=False).values
n_dup = int(dup_mask.sum())
print(f"\nrows involved in duplication: {n_dup}")

if n_dup == 0:
    print("No duplicates. Nothing to fix.")
    raise SystemExit

print("\n--- which class and load ---")
print(pd.crosstab(y[dup_mask], loads[dup_mask]))

print("\n--- which files ---")
print(pd.Series(src[dup_mask]).value_counts().to_string())

# Are the duplicated segments constant / all-zero?
print("\n--- are the duplicated rows degenerate? ---")
sub = df[dup_mask]
print(sub.describe().round(6).to_string())

zero_var = (sub.std() < 1e-12)
if zero_var.any():
    print(f"\nzero-variance features among duplicates: "
          f"{list(sub.columns[zero_var])}")
    print("This usually means a flat or constant signal segment.")

# Check whether the same file appears twice in the manifest
print("\n--- manifest sanity: any file listed more than once? ---")
vc = table.file.value_counts()
print("no repeats" if (vc == 1).all() else vc[vc > 1].to_string())

# Check whether two different files hold identical signals
print("\n--- identical raw signals across different files? ---")
sigs = {}
for r in table.itertuples():
    s = m.load_signal(DATA_DIR / r.file)
    key = (len(s), float(np.round(s[:1000].sum(), 6)))
    sigs.setdefault(key, []).append(r.file)
clashes = {k: v for k, v in sigs.items() if len(v) > 1}
if clashes:
    for k, v in clashes.items():
        print(f"  same length+prefix sum: {v}")
else:
    print("  none")

# How many duplicate rows would cross a train/test boundary?
print("\n--- do duplicates straddle the pooled split? ---")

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

from sklearn.model_selection import StratifiedShuffleSplit

sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=m.SEED)
tr, te = next(sss.split(df, y))
key = df.round(9).astype(str).agg("|".join, axis=1)
train_keys = set(key.iloc[tr])
leaked = sum(1 for k in key.iloc[te] if k in train_keys)
print(f"test segments whose exact feature row also appears in train: {leaked}"
      f"  ({leaked / len(te) * 100:.2f}% of the test set)")
if leaked:
    print("This inflates the pooled accuracy. Deduplicate before reporting.")
else:
    print("No cross-split leakage. The duplicates are within-split only.")
