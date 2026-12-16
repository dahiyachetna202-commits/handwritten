# Changelog

All notable changes are documented here. The format follows Keep a Changelog
and the project uses Semantic Versioning.

## [1.0.0-ijies-r1] - 2026-12-15

First public release, matching the state that produced the revised IJIES
manuscript (Paper ID 20266641, Revision R1).

### Added
- Handwriting Subject-Task Graph (HSTG) builder with intra-writer and
  same-task inter-writer edges, symmetric self-loop normalisation
  (`src/hwssdcl/graph/`).
- Split-space decoupled contrastive objective: repulsion in the graph-free
  ego space, attraction after personalized-PageRank propagation
  (`src/hwssdcl/losses/split_space.py`).
- Handwriting-aware augmentation: family-block masking, task drop, edge
  drop, Gaussian jitter (`src/hwssdcl/augment/`).
- Inductive attachment of new writers via directed reference-to-test edges
  (`src/hwssdcl/graph/inductive.py`).
- Nested writer-level cross-validation under the Algorithm 2 protocol with
  seed schedule and temperature scaling
  (`src/hwssdcl/evaluation/nested_cv.py`).
- Twenty-eight baseline implementations covering classical, recent
  handwriting/small-data, deep flat-vector, supervised graph and
  self-supervised graph families (`src/hwssdcl/baselines/`).
- Mechanism tests for Propositions 2, 3 and 5 and the direction-retention
  measurement of Eq. (13) (`src/hwssdcl/analysis/`).
- Graph-aware perturbation analysis of Eqs. (14) and (15)
  (`src/hwssdcl/analysis/graph_aware_perturbation.py`).
- Cross-disease and cross-device transfer protocol
  (`src/hwssdcl/transfer/`).
- Writer-level cluster bootstrap, DeLong, Wilcoxon-Holm and
  Nadeau-Bengio tests (`src/hwssdcl/evaluation/`).
- Scripts `00`-`90` reproduce the paper's tables, figures and numerical
  claims.

### Reproducibility
- All splits committed under `splits/`.
- All sampled and selected configurations under `results/selected_configs/`
  and `results/sampled_configs/`.
- All per-writer out-of-fold probabilities under `results/predictions/`.
- Container recipe in `Dockerfile`, dependency lock in
  `requirements-lock.txt`.
