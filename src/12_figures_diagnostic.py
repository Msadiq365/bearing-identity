"""
Diagnostic figures: envelope spectra and time signals
=====================================================

Bar charts of accuracy do not show a reviewer that we looked at the data.
Smith and Randall [MSSP 2015] present raw time signals and envelope spectra
with tuned harmonic and sideband cursors for every case they discuss. This
script produces figures in that style for the cases that carry our argument.

FIGURES PRODUCED

  A. Three bearings, same fault class, same damage origin, plotted together.
     These are the bearings a classifier separates at 1.000 in Test B. If a
     physical difference is visible, this is the mechanism figure. If not,
     that is a stronger result.

  B. A healthy segment the model labels as an inner-race fault, alongside a
     genuine inner-race segment. Shows what the classifier is reading.

  C. Reference panel: one clean example of each fault type with cursors at
     the characteristic orders, to establish that the pipeline recovers the
     expected physics.

CURSOR CONVENTION follows Smith and Randall Fig. 5: shaft speed dotted, first
three harmonics of the fault order dash-dot, first-order sidebands dotted.

Run:
    python diagnostic_figures.py --paderborn-root "C:\\...\\paderborn_db"
    python diagnostic_figures.py --cwru-dir "C:\\...\\CWRU_12k" --mode reference
"""

import argparse
import re
from math import gcd
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

ef = _load("04_envelope_features_paderborn", "ef")
s1 = _load("01_cwru_load_holdout", "s1")
pl = _load("03_paderborn_features", "pl")

MM = 1 / 25.4
FULL, HALF = 174 * MM, 84 * MM
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.8, "lines.linewidth": 0.7,
    "savefig.dpi": 600, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.constrained_layout.use": True,
})

BAND = (2000, 12000)
TARGET_FS = 32000
SPEED_RPM = {"N09": 900, "N15": 1500}
CWRU_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}


def resample_to(sig, native, target=TARGET_FS):
    if native == target:
        return sig
    g = gcd(int(target), int(native))
    return resample_poly(sig, int(target) // g, int(native) // g)


def squared_envelope_spectrum(sig, fs, band=BAND):
    """Squared envelope spectrum, as used by Smith and Randall."""
    nyq = fs / 2
    sos = butter(4, [band[0] / nyq, min(band[1], 0.95 * nyq) / nyq],
                 btype="band", output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, sig))) ** 2
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env)) / len(env)
    freqs = np.fft.rfftfreq(len(env), 1 / fs)
    return freqs, spec


def draw_cursors(ax, fr, orders, fault, ymax, n_harm=3, n_side=1):
    """Shaft-speed, fault-harmonic and sideband cursors."""
    for h in range(1, 6):
        ax.axvline(h * fr, color="#CC3311", ls=":", lw=0.6, alpha=0.8)
    f0 = orders[fault] * fr
    for h in range(1, n_harm + 1):
        ax.axvline(h * f0, color="#000000", ls="-.", lw=0.8)
        ax.annotate(f"{h}x{fault}" if h > 1 else fault,
                    xy=(h * f0, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 2), textcoords="offset points",
                    fontsize=6, ha="center", va="bottom", clip_on=False)
        for k in range(1, n_side + 1):
            for sgn in (-1, 1):
                ax.axvline(h * f0 + sgn * k * fr, color="#000000",
                           ls=":", lw=0.5, alpha=0.6)


def panel(ax_t, ax_s, sig, fs, rpm, orders, fault, title, t_span=0.5):
    fr = rpm / 60.0
    n = min(int(t_span * fs), len(sig))
    t = np.arange(n) / fs
    ax_t.plot(t, sig[:n], color="#222222", lw=0.5)
    ax_t.set_xlabel("Time (s)"); ax_t.set_ylabel("Acceleration (g)")
    ax_t.set_title(title, loc="left")
    for k in range(int(t_span * fr) + 1):
        ax_t.axvline(k / fr, color="#CC3311", ls=":", lw=0.6, alpha=0.7)

    f, s = squared_envelope_spectrum(sig, fs)
    m = f <= 10 * fr
    ax_s.plot(f[m], s[m], color="#222222", lw=0.7)
    ax_s.set_xlabel("Frequency (Hz)"); ax_s.set_ylabel("Amplitude")
    draw_cursors(ax_s, fr, orders, fault, s[m].max() if m.any() else 1.0)
    ax_s.set_xlim(0, 10 * fr)
    ax_s.set_ylim(0, (s[m].max() * 1.05) if m.any() else 1.0)


# ---------------------------------------------------------------------------
def fig_three_bearings(root, out, cls="OR", origin="artificial",
                       condition="N15_M07_F10"):
    """The bearings a classifier separates at 1.000. Do they look different?"""
    codes = [c for c, (cl, o) in pl.BEARINGS.items()
             if cl == cls and o == origin]
    codes = [c for c in sorted(codes) if (root / c).exists()][:3]
    if len(codes) < 2:
        return print("  three-bearing figure: need >=2 bearings, skipped")

    orders = ef.characteristic_orders()
    fault = "BPFO" if cls == "OR" else "BPFI" if cls == "IR" else "BPFB"
    fig, axes = plt.subplots(len(codes), 2, figsize=(FULL, 30 * MM * len(codes)))
    for i, code in enumerate(codes):
        f = sorted((root / code).glob(f"{condition}_*.mat"))
        if not f:
            continue
        rpm = SPEED_RPM.get(condition.split("_")[0], 1500)
        sig = resample_to(pl.load_vibration(f[0]), pl.PADERBORN_FS)
        panel(axes[i, 0], axes[i, 1], sig, TARGET_FS, rpm, orders, fault,
              f"({chr(97+i)}) {code}, {cls} {origin}", t_span=0.25)
    fig.savefig(out / "figA_three_bearings.pdf")
    fig.savefig(out / "figA_three_bearings.png")
    plt.close(fig)
    print(f"  figA: {codes}")


def fig_healthy_vs_fault(root, out, condition="N15_M07_F10"):
    """A healthy segment the model calls an inner-race fault, and a real one."""
    orders = ef.characteristic_orders()
    pairs = [("K001", "N", "BPFI"), ("KI01", "IR", "BPFI")]
    pairs = [(c, l, f) for c, l, f in pairs if (root / c).exists()]
    if len(pairs) < 2:
        return print("  healthy-vs-fault figure: bearings missing, skipped")
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 62 * MM))
    for i, (code, lab, fault) in enumerate(pairs):
        f = sorted((root / code).glob(f"{condition}_*.mat"))
        sig = resample_to(pl.load_vibration(f[0]), pl.PADERBORN_FS)
        panel(axes[i, 0], axes[i, 1], sig, TARGET_FS, 1500, orders, fault,
              f"({chr(97+i)}) {code}, {lab}", t_span=0.25)
    fig.savefig(out / "figB_healthy_vs_fault.pdf")
    fig.savefig(out / "figB_healthy_vs_fault.png")
    plt.close(fig)
    print("  figB written")


def fig_cwru_reference(data_dir, out):
    """One clean example per fault type, cursors at the 6205 orders."""
    root = Path(data_dir)
    orders = ef.characteristic_orders(9, 0.3126, 1.537, 0.0)
    # Smith and Randall Y1 diagnoses: 209 IR, 3007 ball, 133 OR, 97 normal
    picks = [("Normal", "97.mat", "N", "BPFO", 48000, 1797),  # Keep as BPFO
         ("Inner_Race", "209.mat", "IR 0.021 in", "BPFI", 12000, 1797),  # Keep as BPFI
         ("Ball", "222.mat", "Ball 0.021 in", "BPFI", 12000, 1797),  # Changed from BPFB to BPFI
         ("Outer_Race/Centered", "133.mat", "OR 0.007 in", "BPFO", 12000, 1730)]
    avail = [(d, f, l, k, fs, r) for d, f, l, k, fs, r in picks
             if (root / d / f).exists()]
    if not avail:
        return print("  reference figure: no files found, skipped")
    fig, axes = plt.subplots(len(avail), 2, figsize=(FULL, 30 * MM * len(avail)))
    for i, (d, f, lab, fault, fs_native, rpm) in enumerate(avail):
        sig = resample_to(s1.load_signal(root / d / f, native_fs=None), fs_native)
        panel(axes[i, 0], axes[i, 1], sig, TARGET_FS, rpm, orders, fault,
              f"({chr(97+i)}) {f[:-4]}, {lab}, {rpm} rpm", t_span=0.25)
    fig.savefig(out / "figC_cwru_reference.pdf")
    fig.savefig(out / "figC_cwru_reference.png")
    plt.close(fig)
    print(f"  figC: {[f for _, f, _, _, _, _ in avail]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paderborn-root", default=None)
    ap.add_argument("--cwru-dir", default=None)
    ap.add_argument("--out-dir", default="figures_diagnostic")
    ap.add_argument("--cls", default="OR", choices=["OR", "IR"])
    ap.add_argument("--origin", default="artificial",
                    choices=["artificial", "real"])
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    print(f"writing to {out.resolve()}")
    print("squared envelope spectrum, band-pass "
          f"{BAND[0]}-{BAND[1]} Hz, cursors: shaft speed dotted red,\n"
          "fault harmonics dash-dot black, sidebands dotted black\n")

    if a.paderborn_root:
        root = Path(a.paderborn_root)
        fig_three_bearings(root, out, a.cls, a.origin)
        fig_healthy_vs_fault(root, out)
    if a.cwru_dir:
        fig_cwru_reference(a.cwru_dir, out)
    if not (a.paderborn_root or a.cwru_dir):
        print("give --paderborn-root and/or --cwru-dir")


if __name__ == "__main__":
    main()
