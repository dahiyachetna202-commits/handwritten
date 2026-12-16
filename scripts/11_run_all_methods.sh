#!/usr/bin/env bash
# Run every method on every cohort under the shared protocol.
# Produces results/predictions/{cohort}/{method}.csv for all 28 methods
# on each of DARWIN, PDS-77 and NewHandPD.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

METHODS=(
    # classical
    logreg svm_rbf random_forest xgboost l1_hard_ensemble
    # recent handwriting / small-data
    stacking_mitra2024 fuzzy_hybrid_ulrehman2025
    xai_boosting_ho2025 lora_moe_wang2026 tabpfn
    # deep flat
    mlp_flat cnn1d tabnet ft_transformer
    # supervised GNN
    gcn gat appnp population_gcn
    # self-supervised GCL
    dgi grace grace_dcl bgrl sugrl
    regcl pigcl g2cl dgcn_gd
    # proposed
    hw_ssdcl
)
COHORTS=(darwin pds77 newhandpd)

for cohort in "${COHORTS[@]}"; do
    for method in "${METHODS[@]}"; do
        OUT="results/predictions/${cohort}/${method}.csv"
        if [[ -s "$OUT" ]]; then
            echo "[skip] $OUT already exists."
            continue
        fi
        echo "[run]  $method on $cohort -> $OUT"
        python scripts/10_run_nested_cv.py --method "$method" --cohort "$cohort"
    done
done
