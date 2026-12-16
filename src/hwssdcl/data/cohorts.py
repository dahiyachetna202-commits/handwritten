"""Cohort loaders.

The three cohorts share the same shape once characteristics have been
extracted. Each row of a processed parquet is one node of the HSTG
(``writer_id, task, {x_000..x_017}, label, cohort``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .families import TOTAL_CHARACTERISTICS

__all__ = ["CohortLoader", "load_processed", "CohortTable"]


@dataclass(frozen=True)
class CohortTable:
    """Immutable container for a processed cohort."""

    df: pd.DataFrame            # one row per (writer, task)
    name: str
    writers: int
    patients: int
    controls: int
    tasks: tuple[str, ...]
    families_available: tuple[str, ...]

    def writer_ids(self) -> np.ndarray:
        return np.sort(self.df["writer_id"].unique())

    def characteristics(self) -> np.ndarray:
        cols = [f"x_{i:03d}" for i in range(TOTAL_CHARACTERISTICS)]
        return self.df[cols].to_numpy(dtype=np.float32)

    def labels(self) -> np.ndarray:
        return (
            self.df.drop_duplicates("writer_id")
                   .sort_values("writer_id")["label"]
                   .to_numpy(dtype=np.int64)
        )


class CohortLoader:
    """Thin wrapper that turns a cohort YAML into a :class:`CohortTable`."""

    def __init__(self, cohort_cfg: dict):
        self.cfg = cohort_cfg["cohort"]

    def load(self, data_root: str | Path = "data") -> CohortTable:
        df = load_processed(self.cfg["processed_file"], data_root=data_root)
        return CohortTable(
            df=df,
            name=self.cfg["name"],
            writers=int(self.cfg["writers"]["total"]),
            patients=int(self.cfg["writers"]["patients"]),
            controls=int(self.cfg["writers"]["controls"]),
            tasks=tuple(self.cfg["tasks"]["labels"]),
            families_available=tuple(self.cfg["families_available"]),
        )


def load_processed(path: str | Path, data_root: str | Path = "data") -> pd.DataFrame:
    """Load a processed-cohort parquet, searching ``data_root`` if relative."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(data_root).parent / p if Path(data_root).name == "data" else Path(data_root) / p
    if not p.exists():
        raise FileNotFoundError(
            f"Processed cohort file not found: {p}. "
            "Run `make features` or download the processed parquets."
        )
    df = pd.read_parquet(p)
    required = {"writer_id", "task", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Processed file {p} missing columns: {missing}")
    return df
