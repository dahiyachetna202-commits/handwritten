"""Device-shift and cross-disease transfer.

``task_mapping`` is imported lazily because it needs PyTorch.
"""
from .cross_disease import run_cross_disease
from .device_shift import run_device_shift

__all__ = ["run_device_shift", "run_cross_disease"]
