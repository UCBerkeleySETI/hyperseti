"""Hit search (``hitsearch`` in the config).

``search`` finds peaks in a dedoppler plane, ``merge`` drops duplicates, ``features`` adds columns that need the data,
``blanking`` removes found signals before the next pass and ``comb`` handles evenly spaced teeth.
"""
from __future__ import annotations

from .blanking import blank_hit, blank_hits, blank_hits_gpu
from .comb import COMB_COLUMNS, detect_comb_period, harvest_comb_teeth, init_comb_columns
from .extent import get_signal_extents
from .features import hit_features
from .merge import merge_hits
from .search import create_empty_hits_table, hitsearch

__all__ = [
    'blank_hit', 'blank_hits', 'blank_hits_gpu', 'COMB_COLUMNS', 'detect_comb_period', 'harvest_comb_teeth',
    'init_comb_columns', 'get_signal_extents', 'hit_features', 'merge_hits', 'create_empty_hits_table', 'hitsearch',
]
