# Paper-to-code map

Every table, figure, equation and protocol statement of the revised
manuscript has one producing module and one output file.

## Tables

| Paper                | Script                                       | Output                                     |
|----------------------|----------------------------------------------|--------------------------------------------|
| Table 1 (cohorts)    | `scripts/80_make_tables.py --tables 1`       | `tables/table1_cohorts.csv`                |
| Table 2 (tuning)     | `configs/search_spaces/*.yaml`               | n/a (text-only)                            |
| Table 3 (detection)  | `scripts/11_run_all_methods.sh`, then `80 --tables 3` | `tables/table3_detection.csv`      |
| Table 4 (ablation)   | `scripts/20_run_ablations.py`                | `tables/table4_ablation.csv`               |
| Table 5 (transfer)   | `scripts/30_run_transfer.py --controls`      | `tables/table5_transfer_controls.csv`      |
| Table 6 (sensitivity)| `scripts/40_run_sensitivity.py`              | `tables/table6_sensitivity.csv`            |

## Figures

| Paper                     | Script                                         | Output                                 |
|---------------------------|------------------------------------------------|----------------------------------------|
| Fig. 1 (framework)        | `figures/src/fig01_framework.svg` (hand drawn) | `figures/fig01_framework.pdf`          |
| Fig. 2 (detection)        | `scripts/81_make_figures.py --figures 2`       | `figures/fig02_detection.pdf`          |
| Fig. 3 (direction retention) | `scripts/51_direction_retention.py`, then `81 --figures 3` | `figures/fig03_direction_retention.pdf` |
| Fig. 4 (label efficiency) | `scripts/10_run_nested_cv.py --label-fraction`, then `81 --figures 4` | `figures/fig04_label_efficiency.pdf` |
| Fig. 5 (transfer)         | `scripts/30_run_transfer.py --label-fractions`, then `81 --figures 5` | `figures/fig05_transfer_label_fraction.pdf` |
| Fig. 6 (representation)   | `scripts/60_explanations.py`, then `81 --figures 6` | `figures/fig06_representation.pdf`      |
| Fig. 7 (graph-aware deletion) | `scripts/61_graph_aware_perturbation.py`   | `figures/fig07_graph_aware_deletion.pdf`|

## Equations and theory

| Paper reference                 | Module                                                |
|---------------------------------|-------------------------------------------------------|
| Eq. (1), Section 3.3            | `src/hwssdcl/graph/hstg.py`, `graph/normalization.py` |
| Eq. (2)                         | `src/hwssdcl/models/ppr_propagation.py`               |
| Eqs. (3)–(4)                    | `src/hwssdcl/losses/split_space.py`                   |
| Eqs. (5)–(6)                    | `src/hwssdcl/models/gated_attention_mil.py`           |
| Eq. (7)                         | handled implicitly in `graph/hstg.py` + attention pooling |
| Proposition 1                   | `src/hwssdcl/losses/decoupled.py`                     |
| Proposition 2                   | asserted in `tests/test_split_space_gradients.py`     |
| Proposition 3                   | `src/hwssdcl/analysis/mechanism.py::ppr_condition_number` |
| Proposition 4                   | O(Bd) embedding cost; trivially satisfied             |
| Proposition 5 and Eq. (12)      | `src/hwssdcl/analysis/mechanism.py::self_coefficient`, `self_norm_ratio` |
| Eq. (13), rho_DR                | `src/hwssdcl/analysis/direction_retention.py`         |
| Eqs. (14)–(15)                  | `src/hwssdcl/analysis/graph_aware_perturbation.py`    |

## Algorithm 1 and 2

| Paper                         | Module                                              |
|-------------------------------|-----------------------------------------------------|
| Algorithm 1, Stage 1          | `src/hwssdcl/training/stage1_selfsupervised.py`     |
| Algorithm 1, Stage 2          | `src/hwssdcl/training/stage2_supervised.py`         |
| Algorithm 2 (nested protocol) | `src/hwssdcl/evaluation/nested_cv.py`               |
| Inductive attachment          | `src/hwssdcl/graph/inductive.py`                    |

## Statistics (Section 6.2)

| Test                               | Module                                            |
|------------------------------------|---------------------------------------------------|
| Writer-level cluster bootstrap     | `src/hwssdcl/evaluation/cluster_bootstrap.py`     |
| DeLong                             | `src/hwssdcl/evaluation/delong.py`                |
| Wilcoxon signed-rank + Holm        | `src/hwssdcl/evaluation/wilcoxon_holm.py`         |
| Nadeau-Bengio corrected resampled t| `src/hwssdcl/evaluation/nadeau_bengio.py`         |
