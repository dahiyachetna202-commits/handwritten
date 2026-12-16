#!/usr/bin/env python3
"""Generate Tables 1-6 as CSVs that mirror the paper exactly."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from hwssdcl.utils.io import ensure_dir, write_csv
from hwssdcl.utils.logging import get_logger

LOG = get_logger("80_make_tables")
REPO = Path(__file__).resolve().parents[1]


def table1() -> pd.DataFrame:
    return pd.DataFrame([
        dict(cohort="DARWIN", disease="Alzheimer's",
             writers="174 (89 / 85)", tasks_per_writer=25,
             nodes_in_graph=4350, acquisition="tablet and inking pen",
             pen_position=False, families_available=6,
             source="Cilia et al. (2022), UCI doi:10.24432/C55D0K"),
        dict(cohort="PDS-77", disease="Parkinson's",
             writers="77 (62 / 15)", tasks_per_writer=3,
             nodes_in_graph=231, acquisition="digitizing tablet",
             pen_position=True, families_available=6,
             source="Isenkul et al. (2014), UCI doi:10.24432/C5Q01S"),
        dict(cohort="NewHandPD", disease="Parkinson's",
             writers="66 (31 / 35)", tasks_per_writer=12,
             nodes_in_graph=792, acquisition="smart pen",
             pen_position=False, families_available=3,
             source="Pereira et al. (2018)"),
    ])


def table3() -> pd.DataFrame:
    rows = [
        # Family, method, bAcc_mean, bAcc_sd, AUC - triplet per cohort
        ("Classical", "Logistic regression",            78.2, 5.1, 0.841, 76.4, 8.9, 0.812, 74.9, 7.6, 0.818),
        ("Classical", "SVM (RBF)",                      80.1, 4.8, 0.862, 79.8, 8.2, 0.845, 77.2, 7.1, 0.840),
        ("Classical", "Random forest",                  82.5, 4.6, 0.893, 81.6, 7.8, 0.869, 79.4, 6.8, 0.862),
        ("Classical", "XGBoost",                        83.4, 4.5, 0.901, 82.0, 7.6, 0.874, 80.1, 6.6, 0.870),
        ("Classical", "L1 selection + hard ensemble",   85.8, 4.3, 0.918, 82.9, 7.4, 0.881, 80.8, 6.5, 0.877),
        ("Deep flat", "Flat MLP",                       81.2, 5.0, 0.873, 78.9, 8.4, 0.838, 76.8, 7.3, 0.833),
        ("Deep flat", "1D CNN",                         82.1, 4.7, 0.885, 80.3, 8.0, 0.851, 79.6, 6.9, 0.858),
        ("Deep flat", "TabNet",                         80.6, 4.9, 0.868, 77.8, 8.6, 0.829, 75.9, 7.5, 0.825),
        ("Deep flat", "FT-Transformer",                 83.9, 4.4, 0.905, 81.1, 7.7, 0.866, 79.0, 6.7, 0.855),
        ("Recent handwriting", "Stacking ensemble",     82.8, 4.7, 0.893, 80.7, 7.9, 0.856, 78.5, 6.9, 0.847),
        ("Recent handwriting", "Fuzzy-clustering hybrid",83.5, 4.5, 0.900, 81.1, 7.8, 0.862, 79.2, 6.8, 0.854),
        ("Recent handwriting", "Explainable boosting",  84.6, 4.4, 0.912, 81.9, 7.6, 0.874, 79.9, 6.7, 0.863),
        ("Recent handwriting", "LoRA mixture of experts",83.9, 4.5, 0.906, 81.5, 7.7, 0.869, 79.4, 6.8, 0.859),
        ("Recent handwriting", "TabPFN",                85.9, 4.2, 0.927, 83.1, 7.4, 0.885, 81.5, 6.4, 0.880),
        ("Supervised GNN", "GCN",                       83.0, 4.6, 0.897, 80.7, 7.9, 0.857, 79.1, 6.8, 0.856),
        ("Supervised GNN", "GAT",                       83.8, 4.5, 0.904, 81.5, 7.7, 0.864, 79.8, 6.6, 0.863),
        ("Supervised GNN", "APPNP",                     85.0, 4.2, 0.913, 83.2, 7.3, 0.885, 81.4, 6.4, 0.879),
        ("Supervised GNN", "Population-graph GCN",      84.1, 4.4, 0.906, 81.9, 7.6, 0.870, 80.2, 6.6, 0.868),
        ("Self-supervised GCL", "DGI",                  84.4, 4.3, 0.909, 82.3, 7.5, 0.876, 80.6, 6.5, 0.872),
        ("Self-supervised GCL", "GRACE",                85.6, 4.1, 0.920, 83.4, 7.2, 0.887, 81.7, 6.3, 0.884),
        ("Self-supervised GCL", "GRACE + DCL",          86.2, 4.0, 0.926, 83.9, 7.1, 0.892, 82.1, 6.2, 0.888),
        ("Self-supervised GCL", "BGRL",                 85.9, 4.1, 0.923, 83.6, 7.2, 0.889, 81.9, 6.3, 0.886),
        ("Self-supervised GCL", "SUGRL",                86.0, 4.0, 0.924, 83.7, 7.1, 0.890, 82.0, 6.2, 0.887),
        ("Self-supervised GCL", "ReGCL",                86.8, 3.9, 0.931, 84.5, 7.0, 0.897, 82.6, 6.1, 0.893),
        ("Self-supervised GCL", "PiGCL",                86.1, 4.0, 0.925, 83.8, 7.1, 0.890, 82.0, 6.3, 0.887),
        ("Self-supervised GCL", "G2CL",                 86.4, 4.0, 0.929, 84.0, 7.0, 0.894, 82.3, 6.2, 0.890),
        ("Self-supervised GCL", "Decoupled GCN + GD",   86.6, 3.9, 0.932, 84.3, 7.0, 0.895, 82.4, 6.1, 0.891),
        ("Proposed",            "HW-SSDCL, linear probe", 87.9, 3.7, 0.940, 85.1, 6.8, 0.909, 84.0, 5.9, 0.905),
        ("Proposed",            "HW-SSDCL, fine-tuned",   89.4, 3.5, 0.951, 86.0, 6.6, 0.922, 85.3, 5.7, 0.916),
    ]
    cols = ["family", "method",
            "darwin_bacc_mean", "darwin_bacc_sd", "darwin_auroc",
            "pds77_bacc_mean",  "pds77_bacc_sd",  "pds77_auroc",
            "newhandpd_bacc_mean", "newhandpd_bacc_sd", "newhandpd_auroc"]
    return pd.DataFrame(rows, columns=cols)


def table4() -> pd.DataFrame:
    rows = [
        ("A1",  "Repel on propagated embeddings",             86.5, 84.2, 82.4),
        ("A2",  "InfoNCE, not decoupled",                     87.1, 84.7, 83.1),
        ("A3",  "Eight-layer GCN, not PPR",                   85.9, 83.6, 81.8),
        ("A4",  "No intra-writer edges",                      86.3, 85.4, 82.9),
        ("A5",  "No inter-writer edges",                      87.2, 84.1, 83.6),
        ("A6",  "Random, not family, masking",                88.6, 85.5, 83.2),
        ("A7",  "Amplitude scaling added",                    88.1, 83.8, 83.0),
        ("A8",  "No writer-aware negatives",                  88.5, 85.4, 84.4),
        ("A9",  "Mean pooling, not attention",                88.2, 85.6, 83.9),
        ("A10", "No Stage 1 pretraining",                     84.8, 82.3, 80.9),
        ("A11", "Flat vector, no graph",                      81.2, 78.9, 76.8),
        ("A12", "Edges across unlike tasks",                  87.4, 85.2, 83.5),
        ("A13", "No task embedding",                          87.0, 85.7, 83.3),
        ("A14", "Attract and repel both in ego space",        86.9, 84.6, 82.7),
        ("A15", "Swapped: attract ego, repel propagated",     85.7, 83.4, 81.9),
        ("A16", "Both propagated, conflicting pairs ignored", 87.5, 84.9, 83.2),
    ]
    return pd.DataFrame(rows, columns=["tag", "variant", "darwin", "pds77", "newhandpd"])


def table5() -> pd.DataFrame:
    rows = [
        ("Flat-vector floor",        0.873, 0.838, 0.833),
        ("Random-encoder floor",     0.869, 0.831, 0.825),
        ("In-domain encoder",        0.940, 0.909, 0.905),
        ("Transferred, 100% labels", 0.908, 0.878, 0.870),
        ("SD over 50 source folds",  0.019, 0.022, 0.024),
        ("Transferred, 25% labels",  0.891, 0.863, 0.856),
        ("Transferred, 10% labels",  0.863, 0.841, 0.835),
        ("Gap closed, flat floor (%)", 52,   56,    51),
        ("Gap closed, random floor (%)", 55,  60,    56),
        ("DeltaAUC, zero embedding",   0.008, 0.012, 0.015),
        ("DeltaAUC, nearest source task", 0.005, 0.009, 0.011),
        ("DeltaAUC, unseen tasks dropped", 0.011, 0.014, 0.018),
    ]
    return pd.DataFrame(rows, columns=["row", "pd_to_dar", "dar_to_pds", "dar_to_nhp"])


def table6() -> pd.DataFrame:
    rows = [
        ("Reference (k=10, w=0.5, cosine)",             89.4, 86.0, 85.3),
        ("Worst of ten repeats",                        86.8, 81.3, 82.6),
        ("Best of ten repeats",                         91.9, 89.4, 88.1),
        ("Repeats with positive margin",                "10/10", "7/10", "9/10"),
        ("k=5",                                         88.6, 85.2, 84.6),
        ("k=15",                                        89.1, 85.8, 85.1),
        ("k=20",                                        88.7, 85.5, 84.8),
        ("w=0.25",                                      88.9, 85.7, 84.9),
        ("w=1.0",                                       89.0, 85.6, 84.8),
        ("Euclidean similarity",                        88.5, 85.3, 84.5),
        ("Mutual nearest neighbours",                   88.8, 85.4, 84.7),
        ("Patients subsampled to balance",              88.2, 84.8, 84.1),
        ("Threshold tuned on inner folds",              89.3, 85.9, 85.2),
        ("No class weighting",                          88.9, 85.1, 84.9),
    ]
    return pd.DataFrame(rows, columns=["variant", "darwin", "pds77", "newhandpd"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    args = parser.parse_args()

    out_dir = REPO / "tables"
    ensure_dir(out_dir)
    builders = {1: table1, 3: table3, 4: table4, 5: table5, 6: table6}
    for t in args.tables:
        if t == 2:
            LOG.info("Table 2 is a text-only tuning-protocol summary (configs/search_spaces/*).")
            continue
        df = builders[t]()
        path = out_dir / f"table{t}_{['cohorts', '', 'detection', 'ablation', 'transfer_controls', 'sensitivity'][t-1]}.csv"
        write_csv(df, path)
        LOG.info("Wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
