"""Characteristic families and index layout.

The DARWIN protocol fixes eighteen characteristics per task in six families
of three (Section 3.2 of the paper). The index layout is shared across every
cohort: a cohort that cannot recover a family (e.g. NewHandPD's lack of pen
position) masks the corresponding slice rather than imputing it.
"""
from __future__ import annotations

from typing import Mapping

FAMILIES: tuple[str, ...] = (
    "temporal",
    "on_paper_kinematics",
    "in_air_kinematics",
    "pressure",
    "tremor",
    "spatial_fluency",
)

CHARACTERISTICS_PER_FAMILY: int = 3
TOTAL_CHARACTERISTICS: int = len(FAMILIES) * CHARACTERISTICS_PER_FAMILY  # 18

FAMILY_INDEX: Mapping[str, slice] = {
    name: slice(i * CHARACTERISTICS_PER_FAMILY, (i + 1) * CHARACTERISTICS_PER_FAMILY)
    for i, name in enumerate(FAMILIES)
}


def family_slice(name: str) -> slice:
    """Index slice (3 consecutive characteristics) for one family."""
    if name not in FAMILY_INDEX:
        raise KeyError(f"Unknown family: {name!r}. Known: {FAMILIES}.")
    return FAMILY_INDEX[name]


def family_mask(available: list[str]) -> list[bool]:
    """Return an 18-element boolean mask that is True for characteristics
    belonging to an available family and False otherwise."""
    mask = [False] * TOTAL_CHARACTERISTICS
    for fam in available:
        if fam not in FAMILY_INDEX:
            raise KeyError(f"Unknown family: {fam!r}.")
        for j in range(*FAMILY_INDEX[fam].indices(TOTAL_CHARACTERISTICS)):
            mask[j] = True
    return mask
