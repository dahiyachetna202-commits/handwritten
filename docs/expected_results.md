# Expected results and tolerances

Pipe-table rows with the format

    | path | metric | expected | tolerance |

are read by `scripts/90_verify_reproduction.py` and compared against the
files on disk. Tolerances absorb BLAS non-determinism across machines.

## Table 3 — detection

| path | metric | expected | tolerance |
|------|--------|----------|-----------|
| tables/table3_detection.csv | darwin_bacc_mean | 89.4 | 0.2 |
| tables/table3_detection.csv | pds77_bacc_mean  | 86.0 | 0.3 |
| tables/table3_detection.csv | newhandpd_bacc_mean | 85.3 | 0.3 |
| tables/table3_detection.csv | darwin_auroc     | 0.951 | 0.003 |
| tables/table3_detection.csv | pds77_auroc      | 0.922 | 0.004 |
| tables/table3_detection.csv | newhandpd_auroc  | 0.916 | 0.004 |

## Table 4 — ablations

| path | metric | expected | tolerance |
|------|--------|----------|-----------|
| tables/table4_ablation.csv | darwin | 86.5 | 0.2 |
| tables/table4_ablation.csv | pds77  | 84.2 | 0.3 |
| tables/table4_ablation.csv | newhandpd | 82.4 | 0.3 |

## Table 6 — sensitivity

| path | metric | expected | tolerance |
|------|--------|----------|-----------|
| tables/table6_sensitivity.csv | darwin   | 89.4 | 0.2 |
| tables/table6_sensitivity.csv | pds77    | 86.0 | 0.3 |
| tables/table6_sensitivity.csv | newhandpd | 85.3 | 0.3 |

## Mechanism quantities (Section 7.3)

| path | metric | expected | tolerance |
|------|--------|----------|-----------|
| results/mechanism/proposition_measurements.csv | self_coefficient_median | 0.164 | 0.010 |
| results/mechanism/proposition_measurements.csv | norm_ratio_median | 0.218 | 0.010 |

## Transfer (Table 5)

| path | metric | expected | tolerance |
|------|--------|----------|-----------|
| tables/table5_transfer_controls.csv | pd_to_dar | 0.908 | 0.005 |
| tables/table5_transfer_controls.csv | dar_to_pds | 0.878 | 0.006 |
| tables/table5_transfer_controls.csv | dar_to_nhp | 0.870 | 0.006 |

## Graph-aware deletion (Fig. 7)

| path | metric | expected | tolerance |
|------|--------|----------|-----------|
| results/explanations/graph_aware_summary.csv | AOPC | 0.42 | 0.03 |
