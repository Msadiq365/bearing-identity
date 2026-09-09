"""
Paderborn (KAt) loader + dataset builder
========================================

Paderborn .mat files are not flat like CWRU. Each file holds one MATLAB struct
named after the file, containing a channel array Y. Channels typically include
vibration_1, phase_current_1, phase_current_2, speed, torque, force and
temperature. We want vibration_1, sampled at 64 kHz.

FIRST run the probe to confirm the structure on your copy:

    python paderborn_loader.py --probe

Then build the feature table:

    python paderborn_loader.py

Filename format:  N15_M07_F10_KA01_3.mat
    N15 = 1500 rpm      N09 = 900 rpm
    M07 = 0.7 Nm load   M01 = 0.1 Nm
    F10 = 1000 N radial F04 = 400 N
    KA01 = bearing code, 3 = repetition
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly

ROOT = Path(
    r"C:\Users\FUTB\Desktop\CWRU_Bearing_Data\CWRU_12k_Drive_End_Data\paderborn_db"
)

PADERBORN_FS = 64000      # native vibration sampling rate
TARGET_FS = 12000         # match CWRU so features are comparable
WINDOW = 2048             # same window as Step 1 -> 170.7 ms

# bearing code -> (class, damage origin)
BEARINGS = {
    # healthy
    "K001": ("N", "healthy"), "K002": ("N", "healthy"),
    "K003": ("N", "healthy"), "K004": ("N", "healthy"),
    "K005": ("N", "healthy"), "K006": ("N", "healthy"),
    # artificially damaged, outer ring
    "KA01": ("OR", "artificial"), "KA03": ("OR", "artificial"),
    "KA05": ("OR", "artificial"), "KA06": ("OR", "artificial"),
    "KA07": ("OR", "artificial"), "KA09": ("OR", "artificial"),
    # artificially damaged, inner ring
    "KI01": ("IR", "artificial"), "KI03": ("IR", "artificial"),
    "KI05": ("IR", "artificial"), "KI07": ("IR", "artificial"),
    "KI08": ("IR", "artificial"),
    # real damage, accelerated lifetime tests, outer ring
    "KA04": ("OR", "real"), "KA15": ("OR", "real"), "KA16": ("OR", "real"),
    "KA22": ("OR", "real"), "KA30": ("OR", "real"),
    # real damage, inner ring
    "KI04": ("IR", "real"), "KI14": ("IR", "real"), "KI16": ("IR", "real"),
    "KI17": ("IR", "real"), "KI18": ("IR", "real"), "KI21": ("IR", "real"),
}

# known unreadable file
SKIP_FILES = {"N15_M01_F10_KA08_2.mat"}

FNAME = re.compile(r"(N\d{2})_(M\d{2})_(F\d{2})_([A-Z]+\d+)_(\d+)\.mat", re.I)



# ---------------------------------------------------------------------------
def _unwrap(o):
    """Peel 1x1 ndarray wrappers until we reach a struct or a real array."""
    while isinstance(o, np.ndarray) and o.dtype == object and o.size == 1:
        o = o.reshape(-1)[0]
    return o


def _fields(o):
    o = _unwrap(o)
    if hasattr(o, "_fieldnames"):
        return list(o._fieldnames)
    if isinstance(o, np.ndarray) and o.dtype.names:
        return list(o.dtype.names)
    return []


def _get(o, name):
    """Field access that works for mat_struct and for structured ndarrays."""
    o = _unwrap(o)
    if hasattr(o, name):
        return getattr(o, name)
    if isinstance(o, np.ndarray) and o.dtype.names and name in o.dtype.names:
        return o[name]
    raise AttributeError(name)


def _as_str(v):
    v = _unwrap(v)
    if isinstance(v, np.ndarray):
        v = v.reshape(-1)
        v = v[0] if v.size else ""
    return str(v)


def _channels(Y):
    """Yield (name, data) for every channel in the Y array."""
    Y = np.asarray(Y)
    flat = Y.reshape(-1)
    for item in flat:
        item = _unwrap(item)
        try:
            nm = _as_str(_get(item, "Name"))
            data = np.asarray(_unwrap(_get(item, "Data")), dtype=np.float64).ravel()
        except Exception:
            continue
        yield nm, data


def probe(path):
    """Dump the structure of one file so we can confirm the channel layout."""
    mat = loadmat(str(path), squeeze_me=False, struct_as_record=False)
    keys = [k for k in mat if not k.startswith("__")]
    print(f"\nfile: {path.name}")
    print(f"top-level keys: {keys}")
    for k in keys:
        obj = mat[k]
        print(f"  {k}: type={type(obj).__name__} shape={getattr(obj,'shape',None)}")
        root = _unwrap(obj)
        print(f"    fields: {_fields(root)}")
        if "Y" not in _fields(root):
            print("    (no Y channel array)")
            continue
        Y = _unwrap(_get(root, "Y"))
        print(f"    Y shape: {np.asarray(Y).shape}")
        for i, (nm, d) in enumerate(_channels(Y)):
            rng = f"min={d.min():.4g} max={d.max():.4g}" if d.size else "empty"
            print(f"      [{i}] Name={nm:<24} len={len(d):>8} {rng}")


def load_vibration(path):
    """Return the vibration_1 channel as a 1-D float array."""
    mat = loadmat(str(path), squeeze_me=False, struct_as_record=False)
    keys = [k for k in mat if not k.startswith("__")]
    if not keys:
        raise KeyError(f"{path.name}: empty")
    root = _unwrap(mat[keys[0]])
    if "Y" not in _fields(root):
        raise KeyError(f"{path.name}: no Y channel array, fields={_fields(root)}")
    Y = _unwrap(_get(root, "Y"))

    best = None
    for nm, d in _channels(Y):
        low = nm.lower()
        if "vibration" in low:
            return d
        if best is None or d.size > best[1].size:
            best = (nm, d)
    if best is not None:
        raise KeyError(f"{path.name}: no vibration channel; "
                       f"longest was '{best[0]}' ({best[1].size} samples)")
    raise KeyError(f"{path.name}: no readable channels")


def resample_to(sig, native=PADERBORN_FS, target=TARGET_FS):
    from math import gcd
    if native == target:
        return sig
    g = gcd(int(target), int(native))
    return resample_poly(sig, int(target) // g, int(native) // g)


def segment(sig, window=WINDOW):
    n = len(sig) // window
    return sig[:n * window].reshape(n, window) if n else np.empty((0, window))


# ---- same nine features as Step 1 -----------------------------------------
FEATURE_NAMES = ["rms", "std", "skew", "kurtosis", "p2p",
                 "crest", "mav", "impulse", "energy"]


def _skew(x):
    d = x - x.mean(axis=1, keepdims=True)
    m2 = np.mean(d ** 2, axis=1)
    m3 = np.mean(d ** 3, axis=1)
    return m3 / np.power(m2, 1.5, where=m2 > 0, out=np.ones_like(m2))


def _kurt(x):
    d = x - x.mean(axis=1, keepdims=True)
    m2 = np.mean(d ** 2, axis=1)
    m4 = np.mean(d ** 4, axis=1)
    return m4 / np.power(m2, 2, where=m2 > 0, out=np.ones_like(m2)) - 3.0


def features(x):
    rms = np.sqrt(np.mean(x ** 2, axis=1))
    peak = np.max(np.abs(x), axis=1)
    mav = np.mean(np.abs(x), axis=1)
    e = 1e-12
    return np.column_stack([rms, np.std(x, axis=1), _skew(x), _kurt(x),
                            np.ptp(x, axis=1), peak / (rms + e), mav,
                            peak / (mav + e), np.sum(x ** 2, axis=1)])


# ---------------------------------------------------------------------------
def build(root, max_files_per_bearing=None, condition=None):
    rows, meta = [], []
    bearings = sorted(p for p in root.iterdir() if p.is_dir())
    if not bearings:
        sys.exit(f"no bearing folders under {root}")

    for bdir in bearings:
        code = bdir.name.upper()
        if code not in BEARINGS:
            print(f"  skip {code}: not in the bearing table")
            continue
        cls, origin = BEARINGS[code]
        files = sorted(bdir.glob("*.mat"))
        if condition:
            files = [f for f in files if f.name.startswith(condition)]
        if max_files_per_bearing:
            files = files[:max_files_per_bearing]

        kept = 0
        for f in files:
            if f.name in SKIP_FILES:
                continue
            m = FNAME.match(f.name)
            if not m:
                continue
            speed, torque, force, _, rep = m.groups()
            try:
                sig = load_vibration(f)
            except Exception as e:
                print(f"  !! {f.name}: {e}")
                continue
            segs = segment(resample_to(sig))
            if not len(segs):
                continue
            rows.append(features(segs))
            for _ in range(len(segs)):
                meta.append({"bearing": code, "cls": cls, "origin": origin,
                             "speed": speed, "torque": torque, "force": force,
                             "condition": f"{speed}_{torque}_{force}",
                             "rep": int(rep), "file": f.name})
            kept += len(segs)
        print(f"  {code:<6} {cls:<3} {origin:<11} {len(files):>3} files -> {kept:>5} segments")

    if not rows:
        sys.exit("nothing loaded")
    X = pd.DataFrame(np.vstack(rows), columns=FEATURE_NAMES)
    M = pd.DataFrame(meta)
    return pd.concat([X, M], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--probe", action="store_true",
                    help="dump the structure of one file and stop")
    ap.add_argument("--condition", default=None,
                    help="e.g. N15_M07_F10 to use one operating condition only")
    ap.add_argument("--max-files", type=int, default=None,
                    help="cap files per bearing, useful for a fast first pass")
    ap.add_argument("--out", default="paderborn_features.csv")
    a = ap.parse_args()
    root = Path(a.root)
    if not root.exists():
        sys.exit(f"not found: {root}")

    if a.probe:
        for bdir in sorted(p for p in root.iterdir() if p.is_dir())[:2]:
            f = sorted(bdir.glob("*.mat"))
            if f:
                probe(f[0])
        return

    print(f"building from {root}")
    print(f"resampling {PADERBORN_FS} -> {TARGET_FS} Hz, "
          f"window {WINDOW} = {WINDOW/TARGET_FS*1000:.1f} ms\n")
    df = build(root, a.max_files, a.condition)

    print(f"\ntotal segments: {len(df)}")
    print("\nby class and damage origin:")
    print(pd.crosstab(df.cls, df.origin))
    print("\nby operating condition:")
    print(df.condition.value_counts().to_string())
    print("\nsegments per bearing:")
    print(df.bearing.value_counts().sort_index().to_string())

    dup = df[FEATURE_NAMES].round(9).duplicated().sum()
    print(f"\nduplicate feature rows: {dup}")

    df.to_csv(a.out, index=False)
    print(f"\nwritten to {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
