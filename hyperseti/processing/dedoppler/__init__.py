"""Dedoppler search (``dedoppler`` in the config).

``plans`` chooses the drift trials, ``transform`` sums along them and ``smearing`` corrects for drift within a time
step. ``jetsum`` is the adapter for the default kernel; it needs CuPy, so import it only when it is used.
"""
from __future__ import annotations

from .plans import PLANS, plan_hybrid, plan_optimal, plan_stepped
from .smearing import apply_boxcar_drift, apply_matched_filter
from .transform import dedoppler, dedoppler_cpu, dedoppler_simple, drift_grid

__all__ = [
    'PLANS', 'plan_hybrid', 'plan_optimal', 'plan_stepped', 'apply_boxcar_drift', 'apply_matched_filter',
    'dedoppler', 'dedoppler_cpu', 'dedoppler_simple', 'drift_grid',
]
