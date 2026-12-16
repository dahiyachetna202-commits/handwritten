"""Strictly nested writer-level cross-validation (Algorithm 2).

Every representation-learning step (Stage 1 included) is refit inside each
inner fold; validation and test writers attach one at a time to a graph
built without them (Section 6.1 of the paper).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ..utils.io import ensure_dir, write_csv, write_json
from ..utils.logging import get_logger
from ..utils.seeding import SeedSchedule

__all__ = ["NestedCVRunner", "make_outer_folds", "make_inner_folds"]


def make_outer_folds(writer_ids: np.ndarray, labels: np.ndarray, repeat: int,
                     n_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified k-fold split of WRITERS, seeded as `repeat`."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=repeat)
    return [(writer_ids[tr], writer_ids[te]) for tr, te in skf.split(writer_ids, labels)]


def make_inner_folds(tr_writers: np.ndarray, tr_labels: np.ndarray,
                     repeat: int, outer_fold: int,
                     n_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    seed = 1000 * repeat + outer_fold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(tr_writers[tr], tr_writers[va]) for tr, va in skf.split(tr_writers, tr_labels)]


@dataclass
class NestedCVConfig:
    cohort_name: str
    n_repeats: int = 10
    n_outer_folds: int = 5
    n_inner_folds: int = 5
    n_configs: int = 40


class NestedCVRunner:
    """Runs the Algorithm 2 protocol for a single method on a cohort.

    The actual fit of the method lives behind a user-supplied ``fit_and_score``
    callable. The runner's job is to keep the nested structure sound.
    """

    def __init__(self, cfg: NestedCVConfig, results_dir: str | Path = "results") -> None:
        self.cfg = cfg
        self.results_dir = Path(results_dir)
        self.log = get_logger(f"nested_cv.{cfg.cohort_name}")

    def run(
        self,
        method_name: str,
        writer_ids: np.ndarray,
        labels: np.ndarray,
        fit_and_score: Callable[[SeedSchedule, dict,
                                 np.ndarray, np.ndarray,  # train writers, test writers
                                 np.ndarray, np.ndarray],  # train labels, test labels
                                tuple[np.ndarray, int]],
        sample_configurations: Callable[[np.random.Generator], list[dict]],
    ) -> pd.DataFrame:
        """Return a dataframe of one out-of-fold prediction per (writer, repeat)."""
        rows: list[dict] = []
        all_selected: list[dict] = []
        for r in range(self.cfg.n_repeats):
            rng_cfg = np.random.default_rng(500_000 + r)
            configs = sample_configurations(rng_cfg)
            assert len(configs) == self.cfg.n_configs

            outer = make_outer_folds(writer_ids, labels, repeat=r, n_folds=self.cfg.n_outer_folds)
            for of_idx, (tr_w, te_w) in enumerate(outer):
                tr_mask = np.isin(writer_ids, tr_w)
                tr_lab = labels[tr_mask]

                # Inner-loop selection
                inner = make_inner_folds(tr_w, tr_lab, r, of_idx, self.cfg.n_inner_folds)
                best_mean = -np.inf
                best_cfg = None
                best_epoch_med = -1
                for ci, cfg in enumerate(configs):
                    inner_scores: list[float] = []
                    inner_epochs: list[int] = []
                    for inf_i, (in_w, va_w) in enumerate(inner):
                        sched = SeedSchedule(repeat=r, outer_fold=of_idx, config=ci)
                        preds, epoch = fit_and_score(
                            sched, cfg, in_w, va_w, labels[np.isin(writer_ids, in_w)],
                            labels[np.isin(writer_ids, va_w)],
                        )
                        from .metrics import balanced_accuracy
                        bacc = balanced_accuracy(labels[np.isin(writer_ids, va_w)],
                                                 (preds >= 0.5).astype(int))
                        inner_scores.append(bacc)
                        inner_epochs.append(epoch)
                    mean_score = float(np.mean(inner_scores))
                    if mean_score > best_mean:
                        best_mean = mean_score
                        best_cfg = cfg
                        best_epoch_med = int(np.median(inner_epochs))

                # Refit chosen configuration on all outer-training writers
                sched = SeedSchedule(repeat=r, outer_fold=of_idx, config=0)
                preds, _ = fit_and_score(
                    sched, {**best_cfg, "_fixed_epoch": best_epoch_med},
                    tr_w, te_w, labels[tr_mask],
                    labels[np.isin(writer_ids, te_w)],
                )
                for w_id, p, y in zip(te_w, preds, labels[np.isin(writer_ids, te_w)]):
                    rows.append(dict(
                        writer_id=int(w_id), repeat=r, outer_fold=of_idx,
                        y_true=int(y), prob_raw=float(p),
                        temperature=1.0, prob_calibrated=float(p),
                        decision=int(p >= 0.5), config_id=0,
                        seed=int(sched.model_init),
                    ))
                all_selected.append(dict(
                    repeat=r, outer_fold=of_idx, config=best_cfg,
                    mean_inner_bacc=best_mean, median_epoch=best_epoch_med,
                ))
                self.log.info("[%s] r=%d of=%d selected mean inner bAcc=%.4f",
                              method_name, r, of_idx, best_mean)

        df = pd.DataFrame(rows)
        pred_dir = self.results_dir / "predictions" / self.cfg.cohort_name
        sel_dir = self.results_dir / "selected_configs" / self.cfg.cohort_name
        ensure_dir(pred_dir); ensure_dir(sel_dir)
        write_csv(df, pred_dir / f"{method_name}.csv")
        write_json(all_selected, sel_dir / f"{method_name}.json")
        return df
