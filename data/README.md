# Data

Neither dataset is redistributed here. Download them from their owners and
place them as below, or pass other paths with the scripts' arguments.

## CWRU

Case Western Reserve University Bearing Data Center,
https://engineering.case.edu/bearingdatacenter

Put the 12 kHz drive-end fault records and the normal baseline records
(97 to 100) in `data/CWRU_12k/`. Run `python src/01_cwru_load_holdout.py
--data-dir data/CWRU_12k --scan` to check that every file is recognised.

## Paderborn (KAt)

Paderborn University, Bearing DataCenter, Chair of Design and Drive Technology.
C. Lessmeier, J. K. Kimotho, D. Zimmer, W. Sextro (2016), PHM Society European
Conference.

Unpack each bearing archive into its own folder under `data/paderborn_db/`, for
example `data/paderborn_db/KA01/N15_M07_F10_KA01_1.mat`. The paper uses K001 to
K004, KA01, KA03, KA05, KI01, KI03, KI05, KA04, KA15, KA16, KI04, KI14 and
KI16. The bearing data sheets, which give manufacturer and damage method, come
with the dataset; the values used in the paper are in
`docs/paderborn_artificial_damage.csv`.
