#!/usr/bin/env python3
"""Extract the 18 DARWIN-protocol characteristics from raw signals.

DARWIN distributes its characteristics directly, so only PDS-77 and
NewHandPD go through this path. For each writer and task we build a
:class:`PenTrace` from the raw pen signals and feed it through
``characteristics_from_trace``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hwssdcl.data.extract_characteristics import PenTrace, characteristics_from_trace
from hwssdcl.data.families import TOTAL_CHARACTERISTICS
from hwssdcl.utils.io import ensure_dir, write_parquet
from hwssdcl.utils.logging import get_logger

LOG = get_logger("extract_characteristics")
REPO = Path(__file__).resolve().parents[1]


def _iter_pds77_raw(raw_dir: Path):
    """Yield (writer_id, label, task_name, PenTrace) for every PDS-77 trace."""
    for group_dir, label in [("hw_dataset/control", 0), ("hw_dataset/parkinson", 1)]:
        for f in sorted((raw_dir / "pds77" / group_dir).glob("*.txt")):
            # Each file is "writer_id_task.txt"; the writer id and task
            # live in the filename according to the UCI release.
            parts = f.stem.split("_")
            writer_id = int(parts[0])
            task = parts[1] if len(parts) > 1 else "sst"
            arr = np.loadtxt(f, delimiter=";")
            if arr.size == 0:
                continue
            t, x, y, p, on = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4].astype(bool)
            yield writer_id, label, task, PenTrace(t=t, x=x, y=y, on_paper=on,
                                                    pressure=p / max(p.max(), 1.0))


def _iter_newhandpd_raw(raw_dir: Path):
    """Yield (writer_id, label, task_name, PenTrace) for every NewHandPD trace."""
    import os
    base = raw_dir / "newhandpd"
    if not base.exists():
        raise SystemExit(
            "NewHandPD is not in data/raw/newhandpd/. "
            "Download it manually; see 00_download_data.sh."
        )
    for sub_dir, label in [("HealthySpiral", 0), ("PatientSpiral", 1),
                           ("HealthyMeander", 0), ("PatientMeander", 1)]:
        for f in sorted((base / sub_dir).glob("*.txt")):
            parts = f.stem.split("_")
            writer_id = int(parts[1]) if parts[1].isdigit() else 0
            task = parts[0].lower()
            arr = np.loadtxt(f, delimiter=";")
            if arr.size == 0:
                continue
            # NewHandPD lacks pen position; fill zeros for x/y and feed an
            # empty pressure array (the family is masked downstream).
            t, g = arr[:, 0], arr[:, 1]
            on = np.ones_like(t, dtype=bool)
            trace = PenTrace(t=t, x=np.zeros_like(t), y=np.zeros_like(t),
                             on_paper=on, pressure=g / max(g.max(), 1.0))
            yield writer_id, label, task, trace


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("pds77", "newhandpd"), required=True)
    args = parser.parse_args()

    raw_dir = REPO / "data" / "raw"
    out_path = REPO / "data" / "processed" / (
        "pds77_characteristics.parquet" if args.cohort == "pds77"
        else "newhandpd/characteristics.parquet"
    )
    ensure_dir(out_path.parent)

    iterator = _iter_pds77_raw if args.cohort == "pds77" else _iter_newhandpd_raw

    rows = []
    for writer_id, label, task, trace in iterator(raw_dir):
        x = characteristics_from_trace(trace)
        row = {"writer_id": writer_id, "task": task, "label": label}
        row.update({f"x_{i:03d}": float(x[i]) for i in range(TOTAL_CHARACTERISTICS)})
        rows.append(row)

    df = pd.DataFrame(rows)
    LOG.info("Writing %d rows -> %s", len(df), out_path)
    write_parquet(df, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
