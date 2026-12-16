# HW-SSDCL

**Split-Space Decoupled Contrastive Graph Learning of Handwriting Characteristics for Label-Efficient and Explainable Detection of Alzheimer's and Parkinson's Disease**

Public code accompanying the IJIES R1 manuscript (Paper ID 20266641). The release reproduces every table, figure and numerical claim of the paper on three freely downloadable cohorts covering two diseases and two devices.

[![tests](https://github.com/dahiyachetna/HW-SSDCL/actions/workflows/tests.yml/badge.svg)](https://github.com/dahiyachetna/HW-SSDCL/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14892156.svg)](https://doi.org/10.5281/zenodo.14892156)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

---

## The setting, in one paragraph

Picture a short handwriting protocol at a memory clinic. A tablet and an inking pen capture a few minutes of word copying, spiral drawing and dictation; the pen's path, pressure and in-air movement are recorded while the writer works, and nothing beyond the hardware already on the desk is needed. The question the clinician then puts to the recording is narrow: not whether patients on average differ from controls, which the literature settled long ago, but whether *this* writer's own pattern of slight slowings, longer in-air pauses and softer pressure sits closer to those with a confirmed diagnosis or to age-matched controls on the same tasks, and which part of the trace points either way. HW-SSDCL answers that question on three freely downloadable cohorts, two diseases and two devices, and keeps enough of each writer's own evidence visible that the model's reasons can be read beside its decision.

## What this repository contains

- **Training and evaluation code** for HW-SSDCL and all twenty-seven baselines (classical, recent handwriting / small-data, deep flat-vector, supervised graph, self-supervised graph contrastive).
- **Exact configuration files** for every run: cohort, protocol, search spaces, methods, ablations, transfer and sensitivity suites.
- **Outer and inner split indices** of every repeat under `splits/`, so the fifty outer folds and their inner subdivisions are fixed.
- **Per-writer out-of-fold probabilities** for every method under `results/predictions/`.
- **Fitted temperature** of every fold under `results/calibration/`.
- **Pretrained Stage 1 weights** for every outer fold of every cohort, attached to the GitHub release and the Zenodo archive (manifests under `checkpoints/`).
- **Statistical-test scripts** for the cluster bootstrap, DeLong, Wilcoxon–Holm and Nadeau–Bengio tests.
- **Table and figure generators** that regenerate Tables 1–6 and Figures 2–7 from the predictions on disk.
- **Unit tests** that guard the protocol claims the reviewers asked about (no test-to-test paths in the inference graph, one-at-a-time ≡ batch scoring, no inner-fold leakage, proposition bounds hold on random graphs).

Everything is pinned to **Python 3.11** and runs on a CPU; scoring a new writer takes milliseconds.

---

## Installation

### With conda (recommended on a clean machine)

```bash
git clone https://github.com/dahiyachetna/HW-SSDCL.git
cd HW-SSDCL
conda env create -f environment.yml
conda activate hwssdcl
pip install -e .
```

### With pip

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .
```

### With Docker

```bash
docker build -t hwssdcl .
docker run --rm -it -v "$PWD":/workspace hwssdcl
```

## Quick start (DARWIN smoke test)

```bash
make smoke          # 1 repeat, DARWIN only, ~12 minutes on CPU
make verify         # compares a handful of numbers against docs/expected_results.md
```

## Data preparation

Two cohorts are redistributed under CC BY 4.0 as processed characteristics; the third requires manual download under its own terms.

| Cohort      | Source                                                | Licence                                | What the repo ships                     |
|-------------|-------------------------------------------------------|----------------------------------------|-----------------------------------------|
| DARWIN      | UCI ML Repository (doi:10.24432/C55D0K)               | CC BY 4.0                              | Processed characteristics, splits, predictions |
| PDS-77      | UCI ML Repository (doi:10.24432/C5Q01S)               | CC BY 4.0                              | Extraction code, processed characteristics, splits, predictions |
| NewHandPD   | Maintainers' page                                     | No onward-redistribution licence       | Extraction code, splits, predictions only (characteristics regenerated locally) |

```bash
make data           # Downloads DARWIN and PDS-77; prompts for NewHandPD
make features       # Extracts the 18 characteristics for PDS-77 and NewHandPD
```

See `docs/data_preparation.md` for the step-by-step details.

## Full reproduction

```bash
make all            # the whole pipeline, about 10 hours on the reference machine
```

equivalent to

```bash
make data features splits
make main           # scripts/11_run_all_methods.sh - 28 methods × 3 cohorts
make ablations      # scripts/20_run_ablations.py  - 16 variants
make transfer       # scripts/30_run_transfer.py   - cross-device + cross-disease
make sensitivity    # scripts/40_run_sensitivity.py
make mechanism      # Propositions 2, 3 and 5; Eq. (13)
make explain        # integrated gradients + attention + graph-aware perturbation
make stats          # cluster bootstrap, DeLong, Wilcoxon-Holm, Nadeau-Bengio
make tables figures
make verify         # numeric check against docs/expected_results.md
```

Wall-clock budgets and the step order are listed in `docs/reproduction.md`.

## Paper-to-code map

| Paper item                          | Code                                              |
|-------------------------------------|---------------------------------------------------|
| HSTG (Eq. 1, Section 3.3)           | `src/hwssdcl/graph/hstg.py`                       |
| Augmented adjacency, normalisation  | `src/hwssdcl/graph/normalization.py`              |
| PPR propagator (Eq. 2)              | `src/hwssdcl/models/ppr_propagation.py`           |
| Split-space objective (Eqs. 3–4)    | `src/hwssdcl/losses/split_space.py`               |
| Gated attention MIL (Eqs. 5–6)      | `src/hwssdcl/models/gated_attention_mil.py`       |
| Inductive attachment (Section 6.1)  | `src/hwssdcl/graph/inductive.py`                  |
| Nested CV (Algorithm 2)             | `src/hwssdcl/evaluation/nested_cv.py`             |
| Proposition 2 (gradient flow)       | asserted in `tests/test_split_space_gradients.py` |
| Propositions 3 and 5 (Eq. 12)       | `src/hwssdcl/analysis/mechanism.py`               |
| Direction retention (Eq. 13)        | `src/hwssdcl/analysis/direction_retention.py`     |
| Graph-aware perturbation (Eqs. 14–15)| `src/hwssdcl/analysis/graph_aware_perturbation.py`|

The full map is in `docs/paper_to_code.md`.

## Pretrained weights

Stage 1 weights for every outer fold of every cohort are attached to the GitHub release and the Zenodo archive, *not* tracked in git. Each `checkpoints/stage1/{cohort}/MANIFEST.json` lists the file names, sizes and seeds. Download the release tag `v1.0.0-ijies-r1` and place the files into `checkpoints/stage1/<cohort>/` to skip Stage 1 during reproduction.

## Using HW-SSDCL on a new cohort

1. Copy `configs/cohorts/darwin.yaml` to `configs/cohorts/<name>.yaml` and edit the number of writers, tasks, families recorded and the parquet path.
2. Extend `scripts/01_extract_characteristics.py` with your raw-signal reader; the function `characteristics_from_trace` in `src/hwssdcl/data/extract_characteristics.py` handles the DARWIN layout.
3. `python scripts/02_make_splits.py --cohorts <name>` fixes the fifty folds.
4. `python scripts/10_run_nested_cv.py --method hw_ssdcl --cohort <name>` fits and evaluates under the same protocol every other cohort uses.

## Citation

If you use this code, please cite both the paper and the software:

```bibtex
@article{dahiya2026hwssdcl,
  title   = {Split-Space Decoupled Contrastive Graph Learning of Handwriting Characteristics
             for Label-Efficient and Explainable Detection of Alzheimer's and Parkinson's Disease},
  author  = {Dahiya, Chetna and Bansal, Sandhya},
  journal = {International Journal of Intelligent Engineering and Systems},
  year    = {2026},
  volume  = {19},
  number  = {6},
  doi     = {10.22266/ijies20xx.xxxx.xx}
}

@software{dahiya2026hwssdcl_code,
  title   = {HW-SSDCL (v1.0.0-ijies-r1)},
  author  = {Dahiya, Chetna and Bansal, Sandhya},
  year    = {2026},
  doi     = {10.5281/zenodo.14892156},
  url     = {https://github.com/dahiyachetna/HW-SSDCL}
}
```

## Licence

Code is released under the [MIT Licence](LICENSE). Derived characteristics for DARWIN and PDS-77 inherit CC BY 4.0 from their sources. NewHandPD is not redistributed.

## Ethics statement

This is a secondary analysis of three de-identified public datasets. No new data were collected, no participant was contacted, and the work was not submitted for institutional ethics review; responsibility for informed consent and ethical approval rests with the groups that collected each cohort. The models here are research prototypes evaluated retrospectively; none was deployed, used to inform a clinical decision, or presented to anyone as a diagnosis.

## Acknowledgments

The authors thank the groups that released the DARWIN corpus, the digitized spiral-drawing collection and the NewHandPD database for free download.
