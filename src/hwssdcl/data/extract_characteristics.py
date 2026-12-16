"""Compute the 18 DARWIN-protocol characteristics from raw signals.

Only PDS-77 and NewHandPD go through this path (DARWIN distributes its
characteristics directly). Each cohort supplies its own raw-signal reader;
this module handles the arithmetic that turns pen traces into the six
family × three characteristic layout shared by every cohort.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .families import TOTAL_CHARACTERISTICS

__all__ = ["PenTrace", "characteristics_from_trace"]


@dataclass
class PenTrace:
    """A single pen trace (one task of one writer)."""

    t:        np.ndarray    # seconds, shape (N,)
    x:        np.ndarray    # tablet units, shape (N,)
    y:        np.ndarray    # tablet units, shape (N,)
    on_paper: np.ndarray    # bool, shape (N,)
    pressure: np.ndarray    # 0..1, shape (N,) or empty when unavailable


def _safe(v: float) -> float:
    return float(v) if np.isfinite(v) else 0.0


def characteristics_from_trace(trace: PenTrace) -> np.ndarray:
    """Return an 18-vector following the DARWIN protocol family order.

    Families (3 characteristics each):
      0  temporal          : total_time, on_paper_time, in_air_time
      1  on_paper_kinematics: mean_speed_on, mean_accel_on, path_length_on
      2  in_air_kinematics  : mean_speed_in, mean_accel_in, path_length_in
      3  pressure          : mean_pressure, pressure_var, pressure_peaks
      4  tremor            : freq_dom, freq_disp, tremor_power
      5  spatial_fluency   : bbox_area, aspect_ratio, pen_lifts
    """
    out = np.zeros(TOTAL_CHARACTERISTICS, dtype=np.float64)
    if trace.t.size < 2:
        return out

    dt = np.diff(trace.t)
    dt[dt <= 0] = np.median(dt[dt > 0]) if np.any(dt > 0) else 1e-3
    on = trace.on_paper[:-1]
    dx = np.diff(trace.x); dy = np.diff(trace.y)
    speed = np.hypot(dx, dy) / dt
    accel = np.abs(np.diff(speed, prepend=speed[0])) / dt

    # family 0 — temporal
    out[0] = _safe(trace.t[-1] - trace.t[0])
    out[1] = _safe(np.sum(dt[on]))
    out[2] = _safe(np.sum(dt[~on]))

    # family 1 — on-paper kinematics
    out[3] = _safe(np.mean(speed[on])) if np.any(on) else 0.0
    out[4] = _safe(np.mean(accel[on])) if np.any(on) else 0.0
    out[5] = _safe(np.sum(np.hypot(dx[on], dy[on])))

    # family 2 — in-air kinematics
    out[6] = _safe(np.mean(speed[~on])) if np.any(~on) else 0.0
    out[7] = _safe(np.mean(accel[~on])) if np.any(~on) else 0.0
    out[8] = _safe(np.sum(np.hypot(dx[~on], dy[~on])))

    # family 3 — pressure
    if trace.pressure.size == trace.t.size and trace.pressure.size > 0:
        p = trace.pressure[trace.on_paper]
        out[9]  = _safe(np.mean(p)) if p.size else 0.0
        out[10] = _safe(np.var(p))  if p.size else 0.0
        diffp = np.diff(p) if p.size > 1 else np.zeros(0)
        out[11] = _safe(np.sum((diffp[:-1] > 0) & (diffp[1:] <= 0)))

    # family 4 — tremor (FFT over on-paper speed)
    if np.sum(on) > 8:
        v = speed[on]
        spec = np.abs(np.fft.rfft(v - v.mean()))
        freqs = np.fft.rfftfreq(len(v), d=float(np.mean(dt[on])))
        if spec.size:
            out[12] = _safe(freqs[int(np.argmax(spec))])
            out[13] = _safe(np.std(spec))
            out[14] = _safe(np.sum(spec ** 2))

    # family 5 — spatial / fluency
    if np.any(on):
        xs = trace.x[trace.on_paper]
        ys = trace.y[trace.on_paper]
        if xs.size > 1:
            out[15] = _safe((xs.max() - xs.min()) * (ys.max() - ys.min()))
            rng_y  = (ys.max() - ys.min())
            rng_x  = (xs.max() - xs.min())
            out[16] = _safe(rng_x / rng_y) if rng_y > 0 else 0.0
    pen_lifts = int(np.sum(np.diff(trace.on_paper.astype(np.int8)) < 0))
    out[17] = float(pen_lifts)
    return out
