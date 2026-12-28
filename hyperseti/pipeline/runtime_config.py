"""The config a search runs with: ``'auto'`` values resolved from the data, and the gulp plan."""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from ..config import active_methods, config_warnings, drift_plan, is_auto, none_if_auto
from ..core.data_array import DataArray
from ..observation.coarse_channel import check_gulp_size, get_nfpc
from ..processing.preprocess import NEEDS_TIME_STEPS
from ..utils.drift import calc_ndrift
from ..utils.log import get_stage_logger
from .gulps import Gulp, _adjust_auto_gulp_size, auto_overlap, plan_gulps

log_pipeline = get_stage_logger('find_et', 'pipeline')


def _plain_number(val):
    """Convert numpy scalars (or Quantities) to plain Python int/float for YAML serialization."""
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    if hasattr(val, 'value') and np.isscalar(val.value):
        v = val.value
        return int(v) if isinstance(v, (int, np.integer)) else float(v)
    return val


def resolve_runtime_config(config: dict, ds: DataArray, gulp_size: int, n_overlap: int,
                           nfpc: int | None = None) -> dict:
    """Return a deep copy of ``config`` with all effective runtime defaults filled in.

    Resolves the ``'auto'`` values that depend on the observation: ``observation.nfpc``,
    ``dc_spike.enabled``, the active moving bandpass ``window_size``, ``dedoppler.min_dd``,
    ``dedoppler.plan``, ``hitsearch.min_fdistance``, ``pipeline.gulp_size`` and ``pipeline.n_overlap``, and
    switches SK flagging off for data with one time step. The returned dictionary is
    YAML-safe, passes ``validate_config()``, and can be passed back to ``find_et`` to
    reproduce the search.
    """
    cfg = deepcopy(config)
    n_time = int(ds.data.shape[0])

    obs = cfg.setdefault('observation', {})
    if is_auto(obs.get('nfpc')) and nfpc is not None:
        obs['nfpc'] = int(nfpc)
    known_nfpc = not is_auto(obs.get('nfpc'))

    pp = cfg.setdefault('preprocess', {})
    dc = pp.setdefault('dc_spike', {})
    if dc.get('enabled') == 'auto':
        dc['enabled'] = known_nfpc

    if pp.get('normalize', {}).get('enabled', False):
        fl = pp.setdefault('flagging', {})
        methods = active_methods(fl)
        if fl.get('enabled', False) and n_time < 2 and NEEDS_TIME_STEPS.intersection(methods):
            remaining = [m for m in methods if m not in NEEDS_TIME_STEPS]
            if remaining:
                fl['method'] = remaining if isinstance(fl.get('method'), list) else remaining[0]
            else:
                fl['enabled'] = False

        bp = pp['normalize'].setdefault('bandpass', {})
        method = bp.get('method')
        if bp.get('enabled', False) and method in ('moving_average', 'moving_median'):
            block = bp.setdefault(method, {})
            if is_auto(block.get('window_size')):
                n_pts = int(block.get('n_points', 10000))
                block['window_size'] = int(min(max(int(np.ceil(n_pts / max(n_time, 1))), 3), int(gulp_size)))

    dd = cfg.setdefault('dedoppler', {})
    max_dd = _plain_number(dd.get('max_dd', 0.0))
    dd['max_dd'] = max_dd
    if is_auto(dd.get('min_dd')) and float(max_dd) >= 0:
        dd['min_dd'] = -abs(float(max_dd))
    elif not is_auto(dd.get('min_dd')):
        dd['min_dd'] = _plain_number(dd['min_dd'])
    dd['plan'] = drift_plan(cfg)

    hs = cfg.setdefault('hitsearch', {})
    if is_auto(hs.get('min_fdistance')):
        min_dd_val = none_if_auto(dd.get('min_dd'))
        dd_abs = max(abs(float(max_dd or 0.0)), abs(float(min_dd_val)) if min_dd_val is not None else 0.0)
        hs['min_fdistance'] = int(np.ceil(1.25 * calc_ndrift(ds, dd_abs)))
    else:
        hs['min_fdistance'] = int(hs['min_fdistance'])

    pl = cfg.setdefault('pipeline', {})
    pl['gulp_size'] = int(gulp_size)
    pl['n_overlap'] = int(n_overlap)

    return cfg


class _KeepConfig:
    """Sentinel default for find_et overrides: keep the value in pipeline_config."""

    def __repr__(self) -> str:
        return '<keep config value>'

_KEEP = _KeepConfig()


def _plan_search(ds: DataArray, config: dict, gulp_size: int | str | None,
                 n_overlap: int | str | None) -> tuple[dict, list[Gulp]]:
    """Choose the gulp size and overlap, resolve data-dependent config values and plan the gulps.

    Args:
        ds (DataArray): The observation.
        config (dict): Canonical config.
        gulp_size (int, 'auto' or None): As for ``find_et``; ``'auto'`` and None use the config.
        n_overlap (int, 'auto', None or _KEEP): As for ``find_et``.

    Returns:
        (dict, list[Gulp]): The runtime config (``resolve_runtime_config``) and the gulps.

    Raises:
        ValueError: If the overlap is half the gulp size or more.
    """
    n_chan = ds.data.shape[2]
    nfpc = none_if_auto(config['observation'].get('nfpc'))
    nfpc = get_nfpc(ds) if nfpc is None else int(nfpc)

    if is_auto(gulp_size):
        gulp_size = config['pipeline'].get('gulp_size', 'auto')
    gulp_is_auto = is_auto(gulp_size)
    if gulp_is_auto:
        gulp_size = min(nfpc // 4, 2**18) if (nfpc is not None and nfpc >= 4) else 2**18
        log_pipeline.debug(f"auto-selected gulp_size={gulp_size}")
    gulp_size = int(gulp_size)
    if gulp_size > n_chan:
        log_pipeline.info(f"gulp_size ({gulp_size}) > channels in file ({n_chan}); using {n_chan}")
        gulp_size = n_chan

    if n_overlap is _KEEP or n_overlap is None:
        n_overlap = config['pipeline'].get('n_overlap', 'auto')
    overlap_is_auto = is_auto(n_overlap)
    whole_coarse = nfpc is not None and 0 < nfpc <= n_chan and gulp_size >= nfpc
    if gulp_size >= n_chan or whole_coarse:
        n_overlap = 0
    elif overlap_is_auto:
        n_overlap = auto_overlap(ds, config)
    n_overlap = int(n_overlap)
    if gulp_is_auto:
        gulp_size = _adjust_auto_gulp_size(gulp_size, nfpc, n_chan, n_overlap)

    config = resolve_runtime_config(config, ds, gulp_size, n_overlap, nfpc=nfpc)
    log_pipeline.debug(f"Resolved config: {config}")
    for msg in config_warnings(config):
        log_pipeline.warning(msg)

    # plan_gulps aligns gulps to coarse channels; this warns if stride doesn't divide nfpc
    check_gulp_size(nfpc, gulp_size, n_chan, n_overlap, overlap_is_auto=overlap_is_auto)
    if gulp_size < n_chan and not whole_coarse and n_overlap >= gulp_size // 2:
        raise ValueError(
            f"find_et: gulp overlap ({n_overlap} channels) is too large for gulp_size {gulp_size}; "
            f"use a larger gulp_size or a smaller max_dd"
        )
    gulps = plan_gulps(n_chan, gulp_size, n_overlap, nfpc=nfpc)
    log_pipeline.info(f"{len(gulps)} gulps of {gulp_size} channels, overlap {n_overlap}")
    return config, gulps
