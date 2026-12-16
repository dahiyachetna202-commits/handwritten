"""Baseline detectors that share folds, preprocessing and metrics with HW-SSDCL."""
from .registry import DETECTORS, get_detector, register

__all__ = ["DETECTORS", "get_detector", "register"]
