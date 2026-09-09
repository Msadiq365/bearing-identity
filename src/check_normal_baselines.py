"""
Compare the CWRU normal-baseline files from both sources.

You now have two sets in the Normal folder:
    97.mat  98.mat  99.mat  100.mat        (original numbering, 0-3 hp)
    Normal_0.mat ... Normal_3.mat          (Kaggle repackaging, 0-3 hp)

This checks every file against every other one, so you can see which set is
internally distinct and whether the two sets agree.

Run:  python compare_normals.py
"""

import itertools
from pathlib import Path

import numpy as np
from scipy.io import loadmat

NORMAL_DIR = Path(
    r"C:\Users\FUTB\Desktop\CWRU_Bearing_Data\CWRU_12k_Drive_End_Data\CWRU_12k\Normal"
)

SET_A = ["97.mat", "98.mat", "99.mat", "100.mat"]          # 0,1,2,3 hp
SET_B = ["Normal_0.mat", "Normal_1.mat", "Normal_2.mat", "Normal_3.mat"]


def load_de(path):
    """Return the drive-end channel, whatever the variable happens to be called."""
    mat = loadmat(str(path))
    keys = [k for k in mat if k.endswith("_DE_time")]
    if not keys:
        keys = [k for k in mat if not k.startswith("__")
                and isinstance(mat[k], np.ndarray) and mat[k].size > 1000]
    if not keys:
        raise KeyError(f"{path.name}: no usable channel. keys={list(mat)}")
    return np.asarray(mat[keys[0]]).ravel().astype(np.float64), keys[0]


sigs = {}
print("--- files found ---")
for name in SET_A + SET_B:
    p = NORMAL_DIR / name
    if not p.exists():
        print(f"  MISSING  {name}")
        continue
    s, key = load_de(p)
    sigs[name] = s
    print(f"  {name:<16} n={len(s):>8}  var='{key}'  "
          f"rms={np.sqrt(np.mean(s**2)):.5f}")

if len(sigs) < 2:
    raise SystemExit("\nNot enough files to compare.")

print("\n--- pairwise comparison ---")
print(f"{'file A':<16}{'file B':<16}{'same len':<10}{'identical':<11}{'max |diff|':<12}corr")
identical_pairs = []
for a, b in itertools.combinations(sigs, 2):
    sa, sb = sigs[a], sigs[b]
    same_len = len(sa) == len(sb)
    if same_len:
        ident = np.array_equal(sa, sb)
        md = float(np.abs(sa - sb).max())
        corr = float(np.corrcoef(sa, sb)[0, 1])
    else:
        n = min(len(sa), len(sb))
        ident = False
        md = float(np.abs(sa[:n] - sb[:n]).max())
        corr = float(np.corrcoef(sa[:n], sb[:n])[0, 1])
    if ident:
        identical_pairs.append((a, b))
    print(f"{a:<16}{b:<16}{str(same_len):<10}{str(ident):<11}{md:<12.6g}{corr:+.4f}")

print("\n--- verdict ---")
if identical_pairs:
    print("IDENTICAL PAIRS FOUND:")
    for a, b in identical_pairs:
        print(f"   {a} == {b}")
else:
    print("No two files are byte-identical.")


def check_set(label, names):
    present = [n for n in names if n in sigs]
    if len(present) < 2:
        print(f"\n{label}: too few files present to judge")
        return None
    bad = [(a, b) for a, b in itertools.combinations(present, 2)
           if len(sigs[a]) == len(sigs[b]) and np.array_equal(sigs[a], sigs[b])]
    if bad:
        print(f"\n{label}: UNUSABLE, contains duplicates {bad}")
        return False
    print(f"\n{label}: all {len(present)} files are distinct. Usable.")
    return True


ok_a = check_set("SET A (97-100)", SET_A)
ok_b = check_set("SET B (Normal_0-3)", SET_B)

# Do the two sets describe the same recordings?
print("\n--- do the two sets correspond, load for load? ---")
for i, (a, b) in enumerate(zip(SET_A, SET_B)):
    if a in sigs and b in sigs:
        sa, sb = sigs[a], sigs[b]
        n = min(len(sa), len(sb))
        corr = float(np.corrcoef(sa[:n], sb[:n])[0, 1])
        same = np.array_equal(sa[:n], sb[:n])
        print(f"  {i} hp: {a} vs {b}   identical={same}  corr={corr:+.4f}  "
              f"len {len(sa)} vs {len(sb)}")

print("\n--- what to do ---")
if ok_b:
    print("Use SET B. Delete or move SET A out of the Normal folder so the")
    print("scanner does not count both, then add Normal_0..3 to the parser.")
elif ok_a:
    print("Use SET A. Delete or move SET B out of the folder.")
else:
    print("Both sets contain duplicates. The 2 hp normal baseline is not")
    print("recoverable from these downloads. Options: source it elsewhere, or")
    print("exclude the affected load from Normal and say so in the paper.")
