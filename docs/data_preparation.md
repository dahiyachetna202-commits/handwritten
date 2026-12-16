# Data preparation

## DARWIN

* Source: UCI Machine Learning Repository, `doi:10.24432/C55D0K`.
* Licence: Creative Commons Attribution 4.0 (CC BY 4.0). Derived
  characteristics may be redistributed with attribution.
* The repository ships the processed parquet at
  `data/processed/darwin_characteristics.parquet`. `make features` is a
  no-op for DARWIN because its characteristics are distributed directly
  by the collectors.

## PDS-77 (Parkinson's spiral drawings)

* Source: UCI Machine Learning Repository, `doi:10.24432/C5Q01S`.
* Licence: CC BY 4.0.
* Raw signals are downloaded by `scripts/00_download_data.sh`. The
  18 characteristics are computed per writer and task by
  `scripts/01_extract_characteristics.py --cohort pds77`, following the
  definitions in `src/hwssdcl/data/extract_characteristics.py`.

## NewHandPD

* Source: maintainers' page, https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/
* Licence: no onward-redistribution licence. The repository does **not**
  ship the characteristics; the user downloads the archive, places it at
  `data/raw/newhandpd/`, and runs
  `scripts/01_extract_characteristics.py --cohort newhandpd`.
* The smart pen records grip axial force and triaxial acceleration but
  no pen position. The temporal, in-air kinematic and spatial / fluency
  families are therefore treated as missing rather than imputed. See
  Section 3.2 of the paper.

## Writer identifiers

Writer codes are the sequential integers each repository already
publishes, reused unchanged. The release adds no linkage the public
cohorts do not already contain, and holds no names, dates of birth,
clinical notes or raw traces.

## Checksums

`data/checksums.sha256` holds `sha256  path` lines for every file the
scripts place under `data/processed/`. `python -m hwssdcl.data.download
__verify__ data/checksums.sha256 data` compares the files on disk to the
expected hashes.
