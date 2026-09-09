"""
R1 control arm: envelope-domain features
========================================

The nine time-domain statistical moments are not what practitioners use for
bearing diagnosis. The standard method is envelope analysis: band-pass filter
around a structural resonance, take the Hilbert envelope, and read the energy
at the bearing characteristic frequencies (BPFO, BPFI, BSF, FTF) and their
harmonics.

This script extracts that feature set from the Paderborn recordings, so the
same protocols can be run on physics-derived features and the result compared
directly against the statistical baseline.

The frequency axis is normalised by shaft rotational frequency, giving ORDERS
rather than Hz. Orders are dimensionless and speed-independent, which is the
whole point: a defect on the outer ring produces energy at the same ORDER
regardless of running speed.

BEARING GEOMETRY
    All Paderborn test bearings are 6203 deep-groove ball bearings.
        rolling elements  n = 8
        ball diameter     d = 6.75 mm
        pitch diameter    D = 28.5 mm
        contact angle     0 degrees
    Characteristic orders (multiples of shaft speed) follow from these.
    [VERIFY these against the Paderborn documentation PDF in each bearing
     folder before publishing. The order values are printed at startup.]

Run:
    python envelope_features.py
    python envelope_features.py --max-files 20      (fast first pass)
"""

import argparse
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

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

from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

pl = _load("03_paderborn_features", "pl")

ROOT = Path(
    r"C:\Users\FUTB\Desktop\CWRU_Bearing_Data\CWRU_12k_Drive_End_Data\paderborn_db"
)

NATIVE_FS = 64000
TARGET_FS = 32000        # keep more bandwidth than 12 kHz: envelope analysis
                         # needs the high-frequency resonance region
WINDOW_S = 1.0           # seconds per segment
BAND = (2000, 12000)     # band-pass for the resonance region, Hz

# 6203 bearing geometry
N_BALLS, D_BALL, D_PITCH, CONTACT = 8, 6.75, 28.5, 0.0

# shaft speed from the filename prefix
SPEED_RPM = {"N09": 900, "N15": 1500}

FNAME = re.compile(r"(N\d{2})_(M\d{2})_(F\d{2})_([A-Z]+\d+)_(\d+)\.mat", re.I)


def characteristic_orders(n=N_BALLS, d=D_BALL, D=D_PITCH, theta=CONTACT):
    r = (d / D) * np.cos(np.deg2rad(theta))
    return {
        "BPFO": n / 2 * (1 - r),
        "BPFI": n / 2 * (1 + r),
        # Ball (roller) spin frequency. Smith and Randall [MSSP 2015] Table 2
        # give 2.357 for the 6205 drive-end and 1.994 for the 6203 fan-end
        # bearing, i.e. BSF itself, not 2 x BSF. Their Table 1 states the
        # expected ball-fault signature as "BSF and harmonics (even harmonics
        # often dominant), sidebands spaced at FTF, harmonics of FTF", so the
        # centre order is BSF and the 2nd harmonic is captured by n_harm.
        # An earlier revision used 2 x BSF as the centre and consequently
        # missed BSF itself.
        "BSF":  D / (2 * d) * (1 - r ** 2),
        "FTF":  0.5 * (1 - r),
    }


ORDERS = characteristic_orders()


def envelope_spectrum(sig, fs, band=BAND):
    """Band-pass, Hilbert envelope, DC removed, magnitude spectrum."""
    nyq = fs / 2
    hi = min(band[1], 0.95 * nyq)
    sos = butter(4, [band[0] / nyq, hi / nyq], btype="band", output="sos")
    filt = sosfiltfilt(sos, sig)
    env = np.abs(hilbert(filt))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env))
    freqs = np.fft.rfftfreq(len(env), 1 / fs)
    return freqs, spec


def band_stats(orders_axis, spec, centre, half=0.10, n_harm=3):
    """Peak, band energy and harmonic energy around a characteristic order.

    Cage-sideband features were tested and removed. Bands at centre +/- k*FTF
    returned their LARGEST values on healthy bearings (BPFO_sideE 0.505,
    BPFB_sideE 0.298 for the CWRU normal class, against 0.098 for ball faults),
    so they were capturing broad low-order content rather than defect
    modulation. See the methods note in the paper.
    """
    total = float(np.sum(spec ** 2)) + 1e-12
    peak = band_e = harm_e = 0.0
    for h in range(1, n_harm + 1):
        m = np.abs(orders_axis - centre * h) <= half
        if not m.any():
            continue
        e = float(np.sum(spec[m] ** 2))
        harm_e += e
        if h == 1:
            peak = float(spec[m].max())
            band_e = e
    return peak, band_e / total, harm_e / total


def _build_names(orders):
    names = []
    for k in orders:
        names += [f"{k}_peak", f"{k}_bandE", f"{k}_harmE"]
    return names + ["env_kurt", "env_rms", "ord_centroid", "ord_entropy",
                    "nonsync_ratio"]


FEATURE_NAMES = _build_names(ORDERS)


def features_from_segment(seg, fs, rpm):
    fr = rpm / 60.0                       # shaft rotational frequency, Hz
    freqs, spec = envelope_spectrum(seg, fs)
    orders = freqs / fr                   # dimensionless
    keep = orders <= 40                   # ignore very high orders
    orders, spec = orders[keep], spec[keep]

    row = []
    for k, o in ORDERS.items():
        row += list(band_stats(orders, spec, o))

    p = spec ** 2
    tot = float(p.sum()) + 1e-12
    pn = p / tot
    env = np.abs(hilbert(seg))
    d = env - env.mean()
    m2 = np.mean(d ** 2) + 1e-12

    centroid = float(np.sum(orders * pn))
    entropy = float(-np.sum(pn[pn > 0] * np.log(pn[pn > 0])))
    # energy NOT at any shaft-order multiple (non-synchronous content)
    frac = np.abs(orders - np.round(orders))
    nonsync = float(np.sum(p[frac > 0.15]) / tot)

    row += [float(np.mean(d ** 4) / m2 ** 2 - 3.0),
            float(np.sqrt(np.mean(seg ** 2))),
            centroid, entropy, nonsync]
    return row


def resample_to(sig, native=NATIVE_FS, target=TARGET_FS):
    if native == target:
        return sig
    g = gcd(int(target), int(native))
    return resample_poly(sig, int(target) // g, int(native) // g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--out", default="paderborn_envelope_features.csv")
    a = ap.parse_args()
    root = Path(a.root)
    if not root.exists():
        sys.exit(f"not found: {root}")

    print("6203 characteristic orders (multiples of shaft speed):")
    for k, v in ORDERS.items():
        print(f"  {k:<5} {v:.4f}")
    print("\nVERIFY these against the Paderborn bearing documentation "
          "before publishing.\n")
    print(f"resample {NATIVE_FS} -> {TARGET_FS} Hz, band-pass {BAND[0]}-"
          f"{BAND[1]} Hz, window {WINDOW_S}s\n")

    win = int(WINDOW_S * TARGET_FS)
    rows, meta = [], []

    for bdir in sorted(p for p in root.iterdir() if p.is_dir()):
        code = bdir.name.upper()
        if code not in pl.BEARINGS:
            continue
        cls, origin = pl.BEARINGS[code]
        files = sorted(bdir.glob("*.mat"))
        if a.max_files:
            files = files[:a.max_files]
        kept = 0
        for f in files:
            if f.name in pl.SKIP_FILES:
                continue
            m = FNAME.match(f.name)
            if not m:
                continue
            speed_code, torque, force, _, rep = m.groups()
            rpm = SPEED_RPM.get(speed_code.upper())
            if rpm is None:
                continue
            try:
                sig = resample_to(pl.load_vibration(f))
            except Exception as e:
                print(f"  !! {f.name}: {e}")
                continue
            n = len(sig) // win
            for i in range(n):
                seg = sig[i * win:(i + 1) * win]
                rows.append(features_from_segment(seg, TARGET_FS, rpm))
                meta.append({"bearing": code, "cls": cls, "origin": origin,
                             "speed": speed_code, "torque": torque,
                             "force": force,
                             "condition": f"{speed_code}_{torque}_{force}",
                             "rpm": rpm, "file": f.name})
            kept += n
        print(f"  {code:<6} {cls:<3} {origin:<11} {len(files):>3} files -> "
              f"{kept:>5} segments")

    if not rows:
        sys.exit("nothing loaded")

    df = pd.concat([pd.DataFrame(rows, columns=FEATURE_NAMES),
                    pd.DataFrame(meta)], axis=1)
    print(f"\ntotal segments: {len(df)}   features: {len(FEATURE_NAMES)}")
    print("\nby class and origin:")
    print(pd.crosstab(df.cls, df.origin))
    print(f"\nduplicate feature rows: "
          f"{df[FEATURE_NAMES].round(9).duplicated().sum()}")
    df.to_csv(a.out, index=False)
    print(f"\nwritten to {Path(a.out).resolve()}")
    print("\nNEXT: rerun the same protocols on this file and compare.")
    print("  python bearing_identity.py --paderborn-csv "
          f"{a.out}   (needs FEATURES updated to the envelope set)")


if __name__ == "__main__":
    main()
