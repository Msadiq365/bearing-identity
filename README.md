# Probe-based measurement of bearing identity and fault information

Code and analysis pipeline for the paper *Probe-based measurement of bearing identity and fault information in vibration-based diagnosis* (submitted to Measurement).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25255214.svg)](https://doi.org/10.5281/zenodo.25255214)

Muawiya Sadiq, Department of Mechanical Engineering, Federal University of
Technology Babura, Nigeria. `msadiq.mec@futb.edu.ng`

---

## What this repository does

Bearing fault diagnosis routinely reports accuracies above 99% on public
benchmarks. Those evaluations divide data at random or by operating condition,
and both divisions keep recordings from the same physical bearing in the
training and test sets. A model can therefore score highly by recognising the
individual bearing rather than the defect it carries.

The code here measures bearing identity and transferable fault information
separately, with two probes on the same data. The identity probe predicts which
bearing produced a segment within one fault class, where the fault label carries
no information. The fault probe predicts the fault class on bearings withheld
from training. Three representations are tested: nine time-domain statistical
moments and seventeen envelope-domain features (five classifiers), and a
raw-signal convolutional network (WDCNN), on the CWRU and Paderborn datasets.

---

## Setup

```
git clone https://github.com/Msadiq365/bearing-identity.git
cd bearing-identity
pip install -r requirements.txt
```

Python 3.9 or later. PyTorch is needed only for the CNN probe (script 14); the
CPU build is enough. See `data/README.md` for obtaining the two datasets;
neither is redistributed here.

---

## Running the analysis

Scripts are numbered in the order they are meant to run. Each takes explicit
paths and writes to its own output directory.

### Data checks

```
python src/check_duplicates.py
python src/check_normal_baselines.py
```

Verifies the two CWRU data issues reported in Section 2.2 of the paper: the
48 kHz healthy baseline against 12 kHz fault records, and the identical
signals in records 98 and 99.

### CWRU protocol comparison

```
python src/01_cwru_load_holdout.py   --data-dir data/CWRU_12k --scan
python src/01_cwru_load_holdout.py   --data-dir data/CWRU_12k
python src/02_cwru_bearing_holdout.py --data-dir data/CWRU_12k
```

Run the `--scan` first. It lists every file found and how the class and motor
load were parsed, and stops. If any row shows `???` the manifest is wrong and
the results will be meaningless.

Produces the ten-class results in Section 3.1 and Tables 4 and 5.

### Feature extraction

```
python src/03_paderborn_features.py            --root data/paderborn_db
python src/04_envelope_features_paderborn.py   --root data/paderborn_db
python src/05_envelope_features_cwru.py        --data-dir data/CWRU_12k
```

The envelope scripts print the characteristic orders they computed. Check these
against Smith and Randall (2015) Table 2 before using the output: BPFI 5.415,
BPFO 3.585, BSF 2.357, FTF 0.3983 for the 6205; 4.947, 3.053, 1.994, 0.3816 for
the 6203 (Table 2 of the paper).

### Bearing identity

```
python src/06_bearing_identity.py --paderborn-csv paderborn_features.csv \
       --out bearing_identity_statistical.json
python src/06_bearing_identity.py --paderborn-csv paderborn_envelope_features.csv \
       --out bearing_identity_envelope.json
python src/07_bearing_holdout_sweep.py --paderborn-csv paderborn_features.csv
```

Produces the statistical and envelope columns of Tables 7 and 8 and Table 9.
The sweep runs every held-out-bearing combination.

### Transfer

```
python src/08_transfer_statistical.py --cwru-dir data/CWRU_12k \
       --paderborn-csv paderborn_features.csv
python src/09_transfer_precomputed.py --source cwru_envelope_features.csv \
       --target paderborn_envelope_features.csv
python src/09_transfer_precomputed.py --source cwru_envelope_features.csv \
       --target paderborn_envelope_features.csv \
       --balance undersample --out-dir step2b_undersample
```

Produces Tables 10, 11 and 12.

### Significance

```
python src/10_significance_tests.py --cwru-dir data/CWRU_12k --model GBM
python src/10_significance_tests.py --cwru-dir data/CWRU_12k --model RF \
       --out stats_tests_rf.json
```

Produces Table 6. All three protocols are evaluated on a common test set so
that predictions are paired and McNemar's test applies.

### CNN identity probe

```
python src/14_cnn_identity_probe.py --quick
python src/14_cnn_identity_probe.py --root data/paderborn_db
```

Runs the identity probe, the fault probe and pooled bearing identification with
WDCNN (Zhang et al., 2017) on the same 16 Paderborn bearings and 2048-sample
segments, under two input scalings (amplitude kept, amplitude removed), three
seeds, 30 epochs, no tuning. Run `--quick` first: it uses synthetic data and
only checks that everything installs and runs. The full run takes about two
hours on a laptop CPU and writes `cnn_identity_summary.csv`,
`cnn_identity_results.json` (every held-out pair, every seed) and
`cnn_identity_log.txt`. Produces the WDCNN columns of Tables 7 and 8.

`docs/paderborn_artificial_damage.csv` lists the manufacturer and damage method
of the six artificially damaged bearings, from the Paderborn bearing data
sheets (Table 1 of the paper). The twin analysis in Section 3.5 rests on it.

### Figures

```
python src/15_figure_identity_probe.py
python src/11_figures_results.py
python src/12_figures_diagnostic.py --paderborn-root data/paderborn_db \
       --cwru-dir data/CWRU_12k
python src/13_graphical_abstract.py
```

`15_figure_identity_probe.py` draws Figure 4 (identity probe against fault
probe for all four representations, and the CNN twin matrix). It needs the
outputs of scripts 06 and 14. `12_figures_diagnostic.py` draws Figures 3 and 5.
`13_graphical_abstract.py` belongs to an earlier version of the paper.

---

## Design decisions worth knowing

**Splits.** Segments are held out by measurement file or by bearing, never at
random, except in the pooled-random protocol which exists precisely to show what
random splitting produces. Two segments from one recording are near-duplicates.

**Scaling.** Scalers are fitted on training data only. Cross-dataset transfer is
reported under two regimes: source-only, representing the case where no target
data exists, and per-domain, which requires unlabelled target samples.

**No hyperparameter tuning.** The object of study is the partition protocol and
the feature representation, not model optimisation. Library defaults are used
throughout.

**CNN training budget.** WDCNN is trained for a fixed 30 epochs with no tuning
and no early stopping, matching the untuned classifiers. The identity probe
checks the budget: the same network identifies bearings almost perfectly, so it
is not undertrained.

**Balanced accuracy** is reported everywhere, with the chance level printed for
every task, because raw accuracy rewards majority-class prediction under the
imbalances present.

**Window overlap.** CWRU envelope segmentation uses 75% overlap because the
records are short and that transfer partition is by dataset. Overlapping windows
are never combined with a random partition. The scripts print a warning.

**A rejected feature.** Cage-sideband features were implemented and discarded;
they returned their largest values on healthy bearings. The code and the reason
remain in `04_envelope_features_paderborn.py`.

---

## Reproducibility

All scripts use fixed random seeds. Cross-dataset results are means over five
seeds; CNN results are means over three seeds. Every script prints its configuration at startup.

Results in the paper were produced with the versions in `requirements.txt` on
Python 3.11, Windows.

---

## Citation

See `CITATION.cff`. An archived release of this repository is on Zenodo:
https://doi.org/10.5281/zenodo.25255214. Please also cite the two datasets:

- Case Western Reserve University Bearing Data Center.
  https://engineering.case.edu/bearingdatacenter
- C. Lessmeier, J. Kimotho, D. Zimmer, and W. Sextro, “Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification,” Jul. 2016.

---

## Licence

MIT, see `LICENSE`. The datasets are governed by their own terms.
