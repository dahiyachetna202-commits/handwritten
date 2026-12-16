# Baselines

Each baseline shares the folds, preprocessing, characteristics and - where
a graph is used - the Handwriting Subject-Task Graph and the gated
attention readout. All 28 methods implement the same two-method interface
through `src/hwssdcl/baselines/_base.py`.

## Family map

| Family                      | Count | Config                                     |
|-----------------------------|-------|--------------------------------------------|
| Classical flat vector       |   5   | `configs/search_spaces/classical.yaml`     |
| Recent handwriting / small  |   5   | `configs/search_spaces/ensembles_recent.yaml` |
| Deep flat                   |   4   | `configs/search_spaces/deep_flat.yaml`     |
| Supervised GNN              |   4   | `configs/search_spaces/gnn_supervised.yaml`|
| Self-supervised GCL         |   9   | `configs/search_spaces/gcl_selfsupervised.yaml` |
| Proposed                    |   1   | `configs/search_spaces/hw_ssdcl.yaml`      |

TabPFN is used without tuning on the same folds and so has
`n_configs: 0`.

## Per-method notes

### Classical

* **logreg, svm_rbf, random_forest, xgboost** - scikit-learn defaults
  with class-weight balancing. XGBoost uses `hist` tree method, early
  stopping at 50 rounds.
* **l1_hard_ensemble** - L1 feature selection followed by a soft-voting
  ensemble of logistic regression, SVM-RBF and XGBoost (Akyurek et al.,
  2026).

### Recent handwriting and small-data

* **stacking_mitra2024** - stacking ensemble from Mitra & Ul Rehman
  (IEEE Access, 2024). Base learners: random forest, SVM-RBF, XGBoost;
  meta learner: logistic regression with CV=5.
* **fuzzy_hybrid_ulrehman2025** - fuzzy c-means membership features
  concatenated with the writer vector, then XGBoost.
* **xai_boosting_ho2025** - histogram-based gradient boosting with
  balanced class weights and early stopping (Ho, Gonzalez & Gogovi,
  2025).
* **lora_moe_wang2026** - low-rank mixture of experts implemented in
  `src/hwssdcl/baselines/recent_handwriting/lora_moe.py`.
* **tabpfn** - TabPFN v2 default ensemble (Hollmann et al., 2025).

### Deep flat

* **mlp_flat, cnn1d, tabnet, ft_transformer** - trained for at most 300
  epochs with early stopping on inner-validation bAcc, patience 20.

### Supervised GNN

* **gcn, gat, appnp, population_gcn** - layers / hidden / dropout drawn
  from the same ranges as HW-SSDCL except for the propagator; APPNP uses
  the same (alpha, K) grid as HW-SSDCL.

### Self-supervised graph contrastive

All share the same encoder depth and width as HW-SSDCL and the same
augmentation probability ranges (0.1-0.3). Stage 1 budget 500 epochs,
Stage 2 budget 200 epochs. Method-specific knobs listed in
`configs/search_spaces/gcl_selfsupervised.yaml`.
