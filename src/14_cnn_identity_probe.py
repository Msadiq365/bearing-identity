"""
CNN identity probe: does a learned representation encode BEARING IDENTITY?
=========================================================================

Extends the bearing-identity study from hand-crafted features to a learned
representation. The same three tests as bearing_identity.py are run with a
standard raw-signal CNN (WDCNN, Zhang et al. 2017) in place of the feature
set + classifier:

  A. Bearing ID, all 16 bearings pooled         chance = 1/16
  B. Bearing ID WITHIN one fault class + origin chance = 1/3 (healthy 1/4)
     (fault label is constant, so it carries no information)
  C. Fault class (IR vs OR), one bearing per class withheld, every
     combination, per damage origin             chance = 0.5

Split discipline is identical to the feature study: A and B hold out whole
measurement FILES (5-fold GroupKFold); C holds out whole BEARINGS.

Two input normalisations are run, because amplitude was the main carrier of
bearing identity for the statistical features (Table 9):
  global  : standardised with the mean and std of the training segments
            (keeps per-bearing amplitude, the analogue of min-max scaling)
  segment : each segment z-scored on its own (removes amplitude entirely)

Nothing is tuned: WDCNN as published, Adam 1e-3, batch 64, 30 epochs, class
weighted cross-entropy, 3 seeds; balanced accuracy averaged over seeds.

Run from the repository root (CPU is enough, about 2 hours on a laptop):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    python src/14_cnn_identity_probe.py --quick     # 1-minute check, synthetic data
    python src/14_cnn_identity_probe.py --root data/paderborn_db

Reads the recordings with the loader in 03_paderborn_features.py.

Outputs: cnn_segments.npz (cache), cnn_identity_results.json,
         cnn_identity_summary.csv, cnn_identity_log.txt
"""

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

# the 16 bearings of the manuscript (Section 2.1), and nothing else
BEARINGS = {
    "K001": ("N", "healthy"), "K002": ("N", "healthy"),
    "K003": ("N", "healthy"), "K004": ("N", "healthy"),
    "KA01": ("OR", "artificial"), "KA03": ("OR", "artificial"), "KA05": ("OR", "artificial"),
    "KI01": ("IR", "artificial"), "KI03": ("IR", "artificial"), "KI05": ("IR", "artificial"),
    "KA04": ("OR", "real"), "KA15": ("OR", "real"), "KA16": ("OR", "real"),
    "KI04": ("IR", "real"), "KI14": ("IR", "real"), "KI16": ("IR", "real"),
}
FS, WINDOW = 12000, 2048          # same segmentation as the statistical feature set
EPOCHS, BATCH, LR, WD = 30, 64, 1e-3, 0.0
SEEDS = (0, 1, 2)
NORMS = ("global", "segment")
LOG = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        LOG.write(s + "\n"); LOG.flush()


# --------------------------------------------------------------------------- data
def build_segments(root, seg_per_file, cache):
    """Read every file of the 16 bearings, resample to 12 kHz, cut 2048-sample
    windows and keep seg_per_file evenly spaced windows per file."""
    if Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        meta = pd.DataFrame(json.loads(str(z["meta"])))
        log(f"loaded cache {cache}: {len(meta)} segments")
        return z["X"], meta
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "paderborn_loader", Path(__file__).resolve().parent / "03_paderborn_features.py")
    loader = importlib.util.module_from_spec(spec); spec.loader.exec_module(loader)
    FNAME, SKIP_FILES = loader.FNAME, loader.SKIP_FILES
    load_vibration, resample_to, segment = loader.load_vibration, loader.resample_to, loader.segment
    X, meta = [], []
    for code, (cls, origin) in BEARINGS.items():
        bdir = Path(root) / code
        files = sorted(bdir.glob("*.mat"))
        if not files:
            sys.exit(f"no files for {code} under {bdir}")
        n = 0
        for f in files:
            if f.name in SKIP_FILES or not FNAME.match(f.name):
                continue
            try:
                segs = segment(resample_to(load_vibration(f)), WINDOW)
            except Exception as e:
                log(f"  !! {f.name}: {e}"); continue
            if not len(segs):
                continue
            idx = np.unique(np.linspace(0, len(segs) - 1, min(seg_per_file, len(segs))).round().astype(int))
            X.append(segs[idx].astype(np.float32))
            meta += [{"bearing": code, "cls": cls, "origin": origin, "file": f.name}] * len(idx)
            n += len(idx)
        log(f"  {code:<5} {cls:<3} {origin:<11} {len(files):>3} files -> {n:>5} segments")
    X = np.concatenate(X)
    meta = pd.DataFrame(meta)
    np.savez_compressed(cache, X=X, meta=meta.to_json(orient="records"))
    return X, meta


def synthetic(n_files=12, seg_per_file=4, rng=np.random.default_rng(0)):
    """Fake data with a bearing-specific gain and resonance, for --quick only."""
    X, meta = [], []
    t = np.arange(WINDOW) / FS
    for b, (code, (cls, origin)) in enumerate(BEARINGS.items()):
        f0, g = 2000 + 150 * b, 1 + 0.1 * b
        rate = {"N": 0, "IR": 108, "OR": 76}[cls]
        for k in range(n_files):
            for _ in range(seg_per_file):
                x = rng.normal(0, 1, WINDOW) + 0.5 * np.sin(2 * np.pi * f0 * t)
                if rate:
                    x += 2 * (np.sin(2 * np.pi * rate * t) > 0.98) * np.sin(2 * np.pi * 3000 * t)
                X.append((g * x).astype(np.float32))
                meta.append({"bearing": code, "cls": cls, "origin": origin, "file": f"{code}_{k}"})
    return np.stack(X), pd.DataFrame(meta)


# --------------------------------------------------------------------------- model
class WDCNN(nn.Module):
    """Zhang et al. (2017), Sensors 17:425: wide first-layer kernel, then 3-wide convolutions."""
    def __init__(self, n_out):
        super().__init__()
        def blk(ci, co, k, s, p):
            return nn.Sequential(nn.Conv1d(ci, co, k, s, p), nn.BatchNorm1d(co), nn.ReLU(), nn.MaxPool1d(2))
        self.body = nn.Sequential(blk(1, 16, 64, 16, 24), blk(16, 32, 3, 1, 1), blk(32, 64, 3, 1, 1),
                                  blk(64, 64, 3, 1, 1), blk(64, 64, 3, 1, 0))
        self.fc = nn.Sequential(nn.Flatten(), nn.LazyLinear(100), nn.BatchNorm1d(100), nn.ReLU())
        self.out = nn.Linear(100, n_out)

    def forward(self, x):
        return self.out(self.fc(self.body(x)))


def normalise(Xtr, Xte, mode):
    if mode == "segment":
        z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)
        return z(Xtr), z(Xte)
    mu, sd = Xtr.mean(), Xtr.std() + 1e-8          # fitted on training segments only
    return (Xtr - mu) / sd, (Xte - mu) / sd


def fit_predict(Xtr, ytr, Xte, n_cls, seed, epochs):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = WDCNN(n_cls)
    net(torch.zeros(2, 1, WINDOW))                  # materialise the lazy layer
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    c = np.bincount(ytr, minlength=n_cls)
    w = torch.tensor(np.where(c > 0, c.sum() / (n_cls * np.maximum(c, 1)), 0.0), dtype=torch.float32)
    Xt, yt = torch.from_numpy(np.ascontiguousarray(Xtr[:, None, :])), torch.from_numpy(ytr)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(len(Xt))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:                          # BatchNorm needs two samples
                continue
            loss = F.cross_entropy(net(Xt[b]), yt[b], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(torch.from_numpy(np.ascontiguousarray(Xte[i:i + 512, None, :]))).argmax(1).numpy()
                               for i in range(0, len(Xte), 512)])


def run_split(X, labels, tr, te, norm, epochs):
    classes = sorted(set(labels))
    y = np.array([classes.index(v) for v in labels])
    Xtr, Xte = normalise(X[tr], X[te], norm)
    scores = []
    for s in SEEDS:
        p = fit_predict(Xtr, y[tr], Xte, len(classes), s, epochs)
        scores.append(balanced_accuracy_score(y[te], p))
    return float(np.mean(scores)), [float(v) for v in scores]


def grouped(X, labels, groups, norm, epochs, n_splits=5):
    """File-level GroupKFold, same fold rule as bearing_identity.py."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    n_splits = min(n_splits, len(set(groups)))
    out = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, labels, groups):
        if len(set(labels[tr])) < len(set(labels)) or len(set(labels[te])) < 2:
            continue
        out.append(run_split(X, labels, tr, te, norm, epochs)[0])
    return float(np.mean(out)), float(np.std(out)), len(out)


# --------------------------------------------------------------------------- main
def main():
    global LOG, SEEDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/paderborn_db")
    ap.add_argument("--seg-per-file", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--tests", default="B,C,A", help="which tests to run, in order")
    ap.add_argument("--quick", action="store_true", help="synthetic data, 1 seed, 3 epochs: checks the code runs")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 1)
    tag = "quick_" if a.quick else ""
    LOG = open(f"{tag}cnn_identity_log.txt", "a", encoding="utf-8")
    log(f"\n=== run {time.strftime('%Y-%m-%d %H:%M')}  torch {torch.__version__}  threads {torch.get_num_threads()}")

    if a.quick:
        X, meta = synthetic(); SEEDS = (0,); epochs = 3
        log("QUICK MODE: synthetic data, results mean nothing")
    else:
        X, meta = build_segments(a.root, a.seg_per_file, "cnn_segments.npz"); epochs = a.epochs
    log(f"segments {len(meta)}  bearings {meta.bearing.nunique()}  files {meta.file.nunique()}  "
        f"epochs {epochs}  seeds {list(SEEDS)}")
    res, rows, t0 = {}, [], time.time()

    for test in [t.strip().upper() for t in a.tests.split(",")]:
        for norm in NORMS:
            if test == "A":
                chance = 1 / meta.bearing.nunique()
                mu, sd, k = grouped(X, meta.bearing.values, meta.file.values, norm, epochs)
                log(f"A all bearings     {norm:<7} {mu:.3f} +/- {sd:.3f}  chance {chance:.3f}  "
                    f"({mu/chance:.1f}x)  folds {k}  [{time.time()-t0:.0f}s]")
                rows.append(dict(test="A", group="all 16", norm=norm, chance=chance, mean=mu, sd=sd))
            if test == "B":
                for (cls, origin), sub in meta.groupby(["cls", "origin"]):
                    i = sub.index.values
                    chance = 1 / sub.bearing.nunique()
                    mu, sd, k = grouped(X[i], sub.bearing.values, sub.file.values, norm, epochs)
                    log(f"B {cls:<2} {origin:<10} {norm:<7} {mu:.3f} +/- {sd:.3f}  chance {chance:.3f}  "
                        f"({mu/chance:.1f}x)  folds {k}  [{time.time()-t0:.0f}s]")
                    rows.append(dict(test="B", group=f"{cls} {origin}", norm=norm, chance=chance, mean=mu, sd=sd))
            if test == "C":
                for origin in ("artificial", "real"):
                    sub = meta[meta.origin == origin]
                    by_cls = {c: sorted(sub.loc[sub.cls == c, "bearing"].unique()) for c in ("IR", "OR")}
                    per = []
                    for combo in itertools.product(*by_cls.values()):
                        te = sub.bearing.isin(combo).values
                        idx = sub.index.values
                        mu, seeds = run_split(X[idx], sub.cls.values, np.where(~te)[0], np.where(te)[0], norm, epochs)
                        per.append(dict(held_out=",".join(combo), mean=mu, seeds=seeds))
                    v = np.array([p["mean"] for p in per])
                    log(f"C {origin:<10} {norm:<7} mean {v.mean():.3f}  sd {v.std(ddof=1) if len(v) > 1 else 0:.3f}  "
                        f"min {v.min():.3f}  max {v.max():.3f}  ({v.mean()/0.5:.1f}x chance)  [{time.time()-t0:.0f}s]")
                    for p in per:
                        log(f"    held out {p['held_out']:<10} {p['mean']:.3f}")
                    res[f"C_{origin}_{norm}"] = per
                    rows.append(dict(test="C", group=origin, norm=norm, chance=0.5, mean=float(v.mean()),
                                     sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                     min=float(v.min()), max=float(v.max())))
            pd.DataFrame(rows).to_csv(f"{tag}cnn_identity_summary.csv", index=False)
            json.dump(dict(rows=rows, per_combination=res, epochs=epochs, seeds=list(SEEDS),
                           seg_per_file=a.seg_per_file, n_segments=len(meta)),
                      open(f"{tag}cnn_identity_results.json", "w"), indent=1)
    log(f"done in {(time.time()-t0)/60:.1f} min; summary in {tag}cnn_identity_summary.csv")


if __name__ == "__main__":
    main()
