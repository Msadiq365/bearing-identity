"""
Envelope-domain features for CWRU
=================================

Companion to envelope_features.py (Paderborn). Produces the SAME 17 feature
columns so the two datasets can be used as source and target of a transfer
experiment.

BEARING GEOMETRY: CWRU drive-end bearings are SKF 6205-2RS JEM.
    rolling elements  n = 9
    ball diameter     d = 0.3126 in
    pitch diameter    D = 1.537  in
    contact angle     0 degrees
CWRU publishes the characteristic frequencies as multiples of shaft speed,
which is what we need. The script prints its computed orders at startup.
[VERIFY against the CWRU bearing data centre page before publishing.]

Note the contrast with Paderborn's 6203: different ball count and geometry
mean DIFFERENT characteristic orders. That is not a problem for transfer, it
is the point. A model trained on CWRU orders is being asked to work on a
bearing whose fault orders sit elsewhere, which is exactly the situation a
plant faces when it installs a new machine.

Run:
    python cwru_envelope_features.py --data-dir "C:\\...\\CWRU_12k"
"""

import argparse
import sys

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

from pathlib import Path

import numpy as np
import pandas as pd

ef = _load("04_envelope_features_paderborn", "ef")
s1 = _load("01_cwru_load_holdout", "s1")

# SKF 6205 drive-end geometry
N_BALLS, D_BALL, D_PITCH, CONTACT = 9, 0.3126, 1.537, 0.0

CWRU_FS = 12000          # fault files
NORMAL_FS = 48000        # healthy baseline files, see Step 1
TARGET_FS = 32000        # match the Paderborn envelope pipeline
WINDOW_S = 1.0
STEP_S = 0.25            # hop between windows. 0.25 s with a 1 s window means
                         # 75% overlap, giving ~4x the segments.
                         #
                         # Overlap is safe HERE because the evaluation split is
                         # by dataset: CWRU is the source, Paderborn the target,
                         # so no two overlapping windows can straddle the split.
                         # Set STEP_S = WINDOW_S (no overlap) for any experiment
                         # that splits WITHIN CWRU.
STEP_S = 0.25            # window advance. 0.25 with a 1.0 s window gives 75%
                         # overlap and 4x the segments. Safe here because the
                         # train/test split is by DATASET, never random, so
                         # overlapping segments cannot straddle it. Set equal
                         # to WINDOW_S for no overlap.

# CWRU shaft speed by motor load, rpm (published with the dataset)
RPM_BY_LOAD = {0: 1797, 1: 1772, 2: 1750, 3: 1730}


def main():
    global STEP_S
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="cwru_envelope_features.csv")
    ap.add_argument("--class-set", choices=["paper10", "all"], default="paper10")
    ap.add_argument("--step", type=float, default=STEP_S,
                    help="hop between windows in seconds; set equal to the "
                         "window length for no overlap")
    a = ap.parse_args()
    root = Path(a.data_dir)
    if not root.exists():
        sys.exit(f"not found: {root}")
    STEP_S = a.step

    # swap the module-level geometry so ef.features_from_segment uses 6205
    ef.ORDERS = ef.characteristic_orders(N_BALLS, D_BALL, D_PITCH, CONTACT)
    ef.FEATURE_NAMES = ef._build_names(ef.ORDERS)

    print("SKF 6205 characteristic orders (multiples of shaft speed):")
    for k, v in ef.ORDERS.items():
        print(f"  {k:<5} {v:.4f}")
    print("\nCompare against Paderborn 6203:")
    for k, v in ef.characteristic_orders().items():
        print(f"  {k:<5} {v:.4f}")
    print("\nVERIFY both against the published bearing data before using.\n")

    table = s1.discover(root)
    if a.class_set == "paper10":
        table = table[table.cls.isin(s1.PAPER10)].reset_index(drop=True)

    win = int(WINDOW_S * TARGET_FS)
    step = int(STEP_S * TARGET_FS)
    print(f"window {WINDOW_S}s, step {STEP_S}s "
          f"({100*(1-STEP_S/WINDOW_S):.0f}% overlap)\n")
    rows, meta = [], []

    for r in table.itertuples():
        if r.cls is None or "?" in str(r.cls) or pd.isna(r.load_hp):
            continue
        load = int(r.load_hp)
        rpm = RPM_BY_LOAD.get(load)
        if rpm is None:
            continue
        native = NORMAL_FS if r.cls == "N" else CWRU_FS
        sig = s1.load_signal(root / r.file, native_fs=None)   # raw, no resample
        sig = ef.resample_to(sig, native=native, target=TARGET_FS)
        n = 1 + (len(sig) - win) // step if len(sig) >= win else 0
        for i in range(n):
            seg = sig[i * step:i * step + win]
            rows.append(ef.features_from_segment(seg, TARGET_FS, rpm))
            meta.append({"cls": r.cls,
                         "coarse": "N" if r.cls == "N" else r.cls[:-3],
                         "load": load, "rpm": rpm, "file": r.file,
                         "bearing": r.cls,          # one bearing per fine class
                         "origin": "artificial" if r.cls != "N" else "healthy"})

    if not rows:
        sys.exit("nothing extracted")

    df = pd.concat([pd.DataFrame(rows, columns=ef.FEATURE_NAMES),
                    pd.DataFrame(meta)], axis=1)

    print(f"segments {len(df)}   features {len(ef.FEATURE_NAMES)}")
    print("\nsegments per class:")
    print(df.cls.value_counts().sort_index().to_string())
    print(f"\nduplicate feature rows: "
          f"{df[ef.FEATURE_NAMES].round(9).duplicated().sum()}")
    if STEP_S < WINDOW_S:
        print(f"NOTE: {100*(1-STEP_S/WINDOW_S):.0f}% overlap is used. This is "
              "valid ONLY because the\n      transfer split is by dataset. Do "
              "NOT use overlapping segments with a\n      random split.")
    print("\nsanity: mean harmonic energy at each characteristic order")
    hcols = [c for c in ef.FEATURE_NAMES if c.endswith("_harmE")]
    print(df.groupby("coarse")[hcols].mean().round(5).to_string())
    print("\n  IR should peak at BPFI and OR at BPFO.")
    print("  Ball faults: Smith and Randall [MSSP 2015] Table 1 predict BSF")
    print("  harmonics (even often dominant) WITH sidebands at FTF and FTF")
    print("  harmonics, so a raised FTF value for ball faults is the expected")
    print("  signature rather than an artefact.")
    print("  If they do not, check the geometry or the band-pass range.")

    df.to_csv(a.out, index=False)
    print(f"\nwritten to {Path(a.out).resolve()}")
    print("\nNEXT: cross-dataset transfer on envelope features.")
    print("  Both CSVs now share the same 17 feature columns.")


if __name__ == "__main__":
    main()
