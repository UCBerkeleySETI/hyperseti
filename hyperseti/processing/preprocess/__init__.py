"""Preprocessing steps (``preprocess`` in the config), one module per step in the order they run.

``preflag``, ``dc_spike``, ``flagging``, ``normalize`` (with its ``bandpass`` estimators), ``blank_extrema`` and
``block_sk``. ``flags/`` holds the bundled flag files.
"""
from __future__ import annotations

from .bandpass import moving_average_bandpass, moving_median_bandpass
from .blank_extrema import blank_extrema
from .block_sk import block_sk
from .dc_spike import remove_dc_spike
from .flagging import FLAGGING_METHODS, NEEDS_TIME_STEPS
from .normalize import normalize, normalize_cutout
from .preflag import (FLAGS_DIR, blank_edges, bundled_flag_files, edge_channel_mask, load_flag_file, preflag_ranges,
                      range_channel_mask)

__all__ = [
    'moving_average_bandpass', 'moving_median_bandpass', 'blank_extrema', 'block_sk', 'remove_dc_spike',
    'FLAGGING_METHODS', 'NEEDS_TIME_STEPS', 'normalize', 'normalize_cutout', 'FLAGS_DIR', 'blank_edges',
    'bundled_flag_files', 'edge_channel_mask', 'load_flag_file', 'preflag_ranges', 'range_channel_mask',
]
