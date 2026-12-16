#!/usr/bin/env python3
"""Build the nested writer-level split files (Algorithm 2)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hwssdcl.data.cohorts import CohortLoader
from hwssdcl.evaluation.nested_cv import make_inner_folds, make_outer_folds
from hwssdcl.utils.config import load_config
from hwssdcl.utils.io import ensure_dir, write_csv
from hwssdcl.utils.logging import get_logger

LOG = get_logger("make_splits")
REPO = Path(__file__).resolve().parents[1]


def _cohort_cfg_path(name: str) -> Path:
    return REPO / "configs" / "cohorts" / f"{name}.yaml"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    args = parser.parse_args()

    for cohort_name in args.cohorts:
        cfg = load_config(_cohort_cfg_path(cohort_name))
        loader = CohortLoader(cfg)
        table = loader.load()
        writer_ids = table.writer_ids()
        labels = table.labels()

        out_dir = REPO / "splits" / cohort_name
        ensure_dir(out_dir)

        outer_rows = []
        inner_rows = []
        refs: dict = {}
        for r in range(args.repeats):
            outer = make_outer_folds(writer_ids, labels, repeat=r, n_folds=args.outer_folds)
            refs[r] = {}
            for of, (tr, te) in enumerate(outer):
                inner = make_inner_folds(tr, labels[np.isin(writer_ids, tr)],
                                         repeat=r, outer_fold=of, n_folds=args.inner_folds)
                refs[r][of] = {"outer": tr.tolist(),
                               "inner": {inf: list(va) for inf, (_, va) in enumerate(inner)}}
                for w in tr:
                    outer_rows.append(dict(writer_id=int(w), label=int(labels[writer_ids == w][0]),
                                           repeat=r, outer_fold=of, membership="train"))
                for w in te:
                    outer_rows.append(dict(writer_id=int(w), label=int(labels[writer_ids == w][0]),
                                           repeat=r, outer_fold=of, membership="test"))
                for inf, (in_w, va_w) in enumerate(inner):
                    for w in in_w:
                        inner_rows.append(dict(writer_id=int(w), repeat=r, outer_fold=of,
                                               inner_fold=inf, membership="inner_train"))
                    for w in va_w:
                        inner_rows.append(dict(writer_id=int(w), repeat=r, outer_fold=of,
                                               inner_fold=inf, membership="inner_validation"))

        write_csv(pd.DataFrame(outer_rows), out_dir / "outer_folds.csv")
        write_csv(pd.DataFrame(inner_rows), out_dir / "inner_folds.csv")
        with open(out_dir / "reference_sets.json", "w") as fh:
            json.dump(refs, fh, indent=2, sort_keys=True)
        LOG.info("Wrote splits for %s (%d writers)", cohort_name, writer_ids.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
