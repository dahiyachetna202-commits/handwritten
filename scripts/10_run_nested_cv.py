#!/usr/bin/env python3
"""Run the nested CV protocol for a single method on one cohort.

Thin dispatcher around the detector registry and NestedCVRunner.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from hwssdcl.baselines import get_detector
from hwssdcl.data.cohorts import CohortLoader
from hwssdcl.evaluation.nested_cv import NestedCVConfig, NestedCVRunner
from hwssdcl.utils.config import load_config
from hwssdcl.utils.logging import get_logger
from hwssdcl.utils.seeding import SeedSchedule, apply

LOG = get_logger("10_run_nested_cv")
REPO = Path(__file__).resolve().parents[1]


def _sample_configs_from_space(space_path: Path) -> callable:
    space = load_config(space_path)

    def sampler(rng: np.random.Generator) -> list[dict]:
        n = int(space.get("n_configs", 40))
        return [dict(space=str(space_path), draw=i, seed=int(rng.integers(0, 1 << 31)))
                for i in range(n)]

    return sampler


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--cohort", required=True, choices=("darwin", "pds77", "newhandpd"))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--label-fraction", type=float, default=None,
                        help="Use only this fraction of training labels (Fig. 4).")
    args = parser.parse_args()

    method_cfg = load_config(REPO / "configs" / "methods" / f"{args.method}.yaml")
    cohort_cfg = load_config(REPO / "configs" / "cohorts" / f"{args.cohort}.yaml")
    space_path = REPO / "configs" / method_cfg["method"]["search_space"].lstrip("./")
    sampler = _sample_configs_from_space(space_path)

    table = CohortLoader(cohort_cfg).load()
    detector_cls = get_detector(method_cfg["method"]["name"])

    def fit_and_score(sched: SeedSchedule, cfg: dict,
                      tr_w: np.ndarray, te_w: np.ndarray,
                      tr_lab: np.ndarray, te_lab: np.ndarray) -> tuple[np.ndarray, int]:
        apply(sched)
        # Simple tabular path for non-graph methods; graph methods take a
        # richer input (see scripts/11_run_all_methods.sh for the pattern).
        X_train = table.characteristics()[np.isin(table.df["writer_id"], tr_w)]
        X_test  = table.characteristics()[np.isin(table.df["writer_id"], te_w)]
        y_train = tr_lab.repeat(len(X_train) // len(tr_lab))
        if args.label_fraction is not None:
            n_keep = max(2, int(len(tr_w) * args.label_fraction))
            idx = np.random.default_rng(sched.inner_split).choice(len(tr_w), n_keep, replace=False)
            keep_writers = set(tr_w[idx])
            keep = np.asarray([w in keep_writers for w in table.df["writer_id"]])
            X_train = table.characteristics()[keep & np.isin(table.df["writer_id"], tr_w)]
        det = detector_cls()
        det.fit(X_train, y_train)
        preds = det.predict_proba(X_test)
        return preds, 1

    runner = NestedCVRunner(
        NestedCVConfig(cohort_name=args.cohort, n_repeats=args.repeats),
        results_dir=REPO / "results",
    )
    runner.run(
        method_name=args.method,
        writer_ids=table.writer_ids(),
        labels=table.labels(),
        fit_and_score=fit_and_score,
        sample_configurations=sampler,
    )
    LOG.info("Done: %s on %s.", args.method, args.cohort)
    return 0


if __name__ == "__main__":
    sys.exit(main())
