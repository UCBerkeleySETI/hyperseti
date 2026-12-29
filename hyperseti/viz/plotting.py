"""Plotting utilities for hyperseti DataArrays and hit tables.

Re-exports the public plotting interface implemented in ``_axes``, ``spectra``, and ``summary``.
"""
from __future__ import annotations

from ._axes import AUTO_FBIN_MAX_COLUMNS, DRIFT_YAXES, TIME_YAXES, VALID_XAXES, VALID_YAXES, PlotAxes, _get_extent, bool_column
from .spectra import (imshow_dedopp, imshow_waterfall, overlay_hits, plot_event, plot_spectrum,
                      plot_waterfall_and_dedopp)
from .summary import plot_cadence_diagnostics, plot_hit_summary, plot_hits, plot_screening_summary

__all__ = [
    'AUTO_FBIN_MAX_COLUMNS', 'DRIFT_YAXES', 'TIME_YAXES', 'VALID_XAXES', 'VALID_YAXES',
    'PlotAxes', 'bool_column',
    'imshow_dedopp', 'imshow_waterfall', 'plot_spectrum', 'overlay_hits',
    'plot_event', 'plot_waterfall_and_dedopp',
    'plot_hits', 'plot_hit_summary', 'plot_screening_summary', 'plot_cadence_diagnostics',
]
