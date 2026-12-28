"""Running searches: which processing steps run, in what order, on which data and GPU

* ``search``: ``find_et``, the search of one observation
* ``runtime_config``: ``'auto'`` values resolved from the data
* ``gulps``: splitting the band into overlapping gulps
* ``workers``: running the gulps on one or several GPUs
* ``gulp_pipeline``: ``GulpPipeline``, the steps of one gulp
* ``survey``: ``find_et_batch``, the search of many files

The steps themselves are in ``hyperseti.processing``.
"""
from __future__ import annotations

from .gulp_pipeline import GulpPipeline, create_kernel_managers
from .gulps import Gulp, auto_overlap, plan_gulps
from .runtime_config import resolve_runtime_config
from .search import find_et
from .survey import find_et_batch, iter_find_et
from .workers import search_gulps

__all__ = [
    'GulpPipeline', 'create_kernel_managers', 'Gulp', 'auto_overlap', 'plan_gulps', 'resolve_runtime_config',
    'find_et', 'find_et_batch', 'iter_find_et', 'search_gulps',
]
