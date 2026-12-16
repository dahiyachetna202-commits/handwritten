# Reproduction, step by step

## Environment

Reference machine for the published numbers:

| Item     | Value                              |
|----------|------------------------------------|
| OS       | Ubuntu 22.04 LTS                   |
| CPU      | Intel Xeon Gold 6226R, 16 threads  |
| RAM      | 64 GB                              |
| Python   | 3.11.9                             |
| CUDA     | not used; everything runs on CPU   |
| Driver   | n/a                                |

`requirements-lock.txt` pins every package version used for the paper.

## Step order

Every step reads config from `configs/` and writes to `results/`. Steps are
idempotent and skip work whose outputs already exist.

| # | Target        | Script(s)                                                        | Expected wall-clock |
|---|---------------|------------------------------------------------------------------|---------------------|
| 1 | `data`        | `scripts/00_download_data.sh`                                    | 5–10 min            |
| 2 | `features`    | `scripts/01_extract_characteristics.py --cohort {pds77,newhandpd}` | 15–25 min           |
| 3 | `splits`      | `scripts/02_make_splits.py --cohorts darwin pds77 newhandpd`     |  1–2 min            |
| 4 | `main`        | `scripts/11_run_all_methods.sh`                                  |  6–9 h              |
| 5 | `ablations`   | `scripts/20_run_ablations.py`                                    |  3–5 h              |
| 6 | `transfer`    | `scripts/30_run_transfer.py --controls --label-fractions 0.10 0.25 0.50 1.00` | 40–60 min           |
| 7 | `sensitivity` | `scripts/40_run_sensitivity.py`                                  |  2–3 h              |
| 8 | `mechanism`   | `scripts/50_mechanism_checks.py`, `scripts/51_direction_retention.py` | 10–15 min           |
| 9 | `explain`     | `scripts/60_explanations.py`, `scripts/61_graph_aware_perturbation.py` | 20–30 min           |
|10 | `stats`       | `scripts/70_statistical_tests.py`                                |  5 min              |
|11 | `tables`      | `scripts/80_make_tables.py --tables 1 2 3 4 5 6`                 |  1 min              |
|12 | `figures`     | `scripts/81_make_figures.py --figures 2 3 4 5 6 7`               |  5 min              |
|13 | `verify`      | `scripts/90_verify_reproduction.py`                              |  1 min              |

A `make smoke` shortcut runs step 4 for `hw_ssdcl` on DARWIN only, with
one repeat, in roughly 12 minutes on a laptop CPU.

## Determinism

Seeds follow `configs/protocol/seeds.yaml`. On the reference machine, with
the environment variables set in `Dockerfile`, every table and figure
reproduces bit-for-bit. Across machines, the cluster-bootstrap intervals
are stable to 0.001; absolute balanced accuracy differences of up to 0.1
are expected from BLAS non-determinism.

## Troubleshooting

* **Missing NewHandPD** — the dataset has no onward-redistribution
  licence, so `make data` can only remind you to download it. Place the
  archive at `data/raw/newhandpd/` and rerun `make features`.
* **`tabpfn` fails to load** — install `tabpfn>=2.0` separately
  (`pip install -U tabpfn`); it is optional.
* **Checksum mismatch** — delete `data/raw/<cohort>` and rerun
  `make data`. The checksums in `data/checksums.sha256` are byte-exact
  matches against the UCI mirrors as of 2026-11-30.
