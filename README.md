# Bearing identity dominates fault information in vibration features

Code and analysis pipeline for the paper *Bearing identity dominates fault
information in vibration features: evidence from held-out-bearing evaluation*.

Muawiya Sadiq, Department of Mechanical Engineering, Federal University of
Technology Babura, Nigeria. `msadiq.mec@futb.edu.ng`

---

## What this repository does

Bearing fault diagnosis routinely reports accuracies above 99% on public
benchmarks. Those evaluations divide data at random or by operating condition,
and both divisions keep recordings from the same physical bearing in the
training and test sets. A model can therefore score highly by recognising the
individual bearing rather than the defect it carries.

The code here measures how much of that reported performance is attributable to
bearing identity. It compares two feature sets, nine time-domain statistical
moments and seventeen envelope-domain features, across five classifiers, on the
CWRU and Paderborn datasets, under partitions that withhold whole bearings.

---

## Setup

```
git clone https://github.com/USERNAME/bearing-identity
cd bearing-identity
pip install -r requirements.txt
```

Python 3.9 or later. See `data/README.md` for obtaining the two datasets;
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

Produces Tables 1, 2 and 3.

### Feature extraction

```
python src/03_paderborn_features.py            --root data/paderborn_db
python src/04_envelope_features_paderborn.py   --root data/paderborn_db
python src/05_envelope_features_cwru.py        --data-dir data/CWRU_12k
```

The envelope scripts print the characteristic orders they computed. Check these
against Smith and Randall (2015) Table 2 before using the output: BPFI 5.415,
BPFO 3.585, BSF 2.357, FTF 0.3983 for the 6205; 4.947, 3.053, 1.994, 0.3816 for
the 6203.

### Bearing identity

```
python src/06_bearing_identity.py --paderborn-csv paderborn_features.csv \
       --out bearing_identity_statistical.json
python src/06_bearing_identity.py --paderborn-csv paderborn_envelope_features.csv \
       --out bearing_identity_envelope.json
python src/07_bearing_holdout_sweep.py --paderborn-csv paderborn_features.csv
```

Produces Tables 5, 6 and 7. The sweep runs all 36 held-out-bearing
combinations.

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

Produces Tables 8, 9 and 10.

### Significance

```
python src/10_significance_tests.py --cwru-dir data/CWRU_12k --model GBM
python src/10_significance_tests.py --cwru-dir data/CWRU_12k --model RF \
       --out stats_tests_rf.json
```

Produces Table 4. All three protocols are evaluated on a common test set so
that predictions are paired and McNemar's test applies.

### Figures

```
python src/11_figures_results.py
python src/12_figures_diagnostic.py --paderborn-root data/paderborn_db \
       --cwru-dir data/CWRU_12k
python src/13_graphical_abstract.py
```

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
seeds. Every script prints its configuration at startup.

Results in the paper were produced with the versions in `requirements.txt` on
Python 3.11, Windows.

---

## Citation

See `CITATION.cff`. Please also cite the two datasets:

- Case Western Reserve University Bearing Data Center.
  https://engineering.case.edu/bearingdatacenter
- Lessmeier C, Kimotho JK, Zimmer D, Sextro W. Condition monitoring of bearing
  damage in electromechanical drive systems by using motor current signals of
  electric motors: a benchmark data set for data-driven classification.
  European Conference of the PHM Society, 2016.

---

## Licence

MIT, see `LICENSE`. The datasets are governed by their own terms.
