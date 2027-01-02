"""Searching the files of a cadence, then finding events in their hits

find_et_cadence() searches the scans one after another in this process. run_cadence() shares
them between GPUs like ``find_et_batch``.
"""
from __future__ import annotations

import os
from typing import Sequence

import pandas as pd

# The pipeline and output modules are imported in the functions, so that importing cadence stays light
from ..config import check_config_files, on_off_configs
from ..utils.log import get_logger
from .base import EventSearch, get_event_search
from .data_check import search_events
from .result import CadenceResult
from .scan import Scan, parse_cadence

logger = get_logger('hyperseti.cadence')


def run_cadence(filenames: list[str | os.PathLike], pipeline_config: dict | str | None = None,
                pattern: str | list = 'ABACAD', method: str = 'seticore',
                method_kwargs: dict | None = None, off_threshold: float | None = None,
                gpu_id: int | str | list[int] = 0, filename_out: str | None = None,
                events_out: str | None = None, overwrite_obs: bool | None = None,
                data_check: bool | dict | None = None, rejected_out: str | None = None,
                **find_et_kwargs) -> tuple[pd.DataFrame, list[Scan]]:
    """Search every scan of a cadence (in parallel across GPUs), then find events.

    Args:
        filenames (list of str or PathLike): scans in time order.
        pipeline_config (dict, str or None): search options for every scan: a dict, preset
            name or YAML path (missing keys take the defaults; None is the cadence preset).
        pattern (str or list): cadence pattern, e.g. 'ABACAD' (ON = first letter).
        method (str): event search method ('seticore', 'hdbscan' or 'track').
        method_kwargs (dict): options for the event search method.
        off_threshold (float): hitsearch threshold for OFF scans (default: same as ON).
        gpu_id (int, list or str): GPU(s), as find_et_batch.
        filename_out (str): optional hit database for all scans' hits (one observation per
            scan, named by file basename).
        events_out (str): optional CSV file for the events table.
        overwrite_obs (bool): replace an observation already in ``filename_out``. None
            means ``output.hit_database.overwrite_obs`` of the config (default True).
        data_check (bool, dict or None): measure each event in the OFF scans' data and reject it
            if it is there too (see check_events). A dict sets that function's options. None:
            on for ``'track'``, off for the other methods.
        rejected_out (str): optional CSV file for the events that the data check rejected.
        **find_et_kwargs: passed to find_et. Config overrides (threshold, max_dd, set_values, ...)
            apply to every scan, except that off_threshold sets the threshold of OFF scans.

    Returns:
        (pd.DataFrame, list of hyperseti.cadence.Scan): events table and the scans.

    Raises:
        FileExistsError: If overwrite_obs is False and filename_out already holds a scan.
        ValueError: If the pattern does not match the number of files, two scans have the
            same basename (with filename_out), the config is invalid, or on_error is given
            as anything but 'raise'.
    """
    from ..io import load_data
    from ..pipeline import iter_find_et
    from ..processing.output.observations import check_existing_obs, check_unique_names, obs_id, store_hits

    if find_et_kwargs.get('on_error', 'raise') != 'raise':
        raise ValueError("run_cadence needs the hits of every scan: on_error must be 'raise'")
    filenames = [os.fspath(f) for f in filenames]
    event_search = get_event_search(method, **(method_kwargs or {}))   # find mistakes before searching
    on_flags = parse_cadence(pattern, len(filenames))
    config, off_config, find_et_kwargs = on_off_configs(pipeline_config, off_threshold, find_et_kwargs)
    check_config_files(config)
    if filename_out is not None:
        check_unique_names(filenames, obs_id, 'observation')
    if overwrite_obs is None:
        overwrite_obs = bool(config['output']['hit_database']['overwrite_obs'])
    check_existing_obs(filename_out, filenames, overwrite_obs)
    file_configs = [config if is_on else off_config for is_on in on_flags]
    hits = {}
    for res in iter_find_et(filenames, gpu_id=gpu_id, per_file_configs=file_configs, **find_et_kwargs):
        fn = res['filename']
        hits[fn] = res['hits']
        if filename_out is not None:
            store_hits(filename_out, res, overwrite_obs)

    scans = []
    for fn, is_on in zip(filenames, on_flags):
        ds = load_data(fn)
        try:
            scans.append(Scan.from_data_array(hits[fn], ds, is_on))
        finally:
            ds.close()
    events, rejected = search_events(scans, method=event_search, data_check=data_check)
    if events_out is not None:
        events.to_csv(events_out, index=False)
    if rejected_out is not None:
        rejected.to_csv(rejected_out, index=False)
    return events, scans


def find_et_cadence(filenames: list[str | os.PathLike], pipeline_config: dict | str | None = None,
                    pattern: str | Sequence[bool] = 'ABACAD', off_threshold: float | None = None,
                    method: str | EventSearch = 'seticore', method_kwargs: dict | None = None,
                    db_out: str | None = None, overwrite_obs: bool = True,
                    data_check: bool | dict | None = None,
                    **find_et_kwargs) -> CadenceResult:
    """Run ``find_et`` on every scan of a cadence, then search for events.

    Args:
        filenames (list of str or PathLike): Data files in time order.
        pipeline_config (dict, str, or None): Config dict, preset name, YAML path, or ``None``
            (defaults to ``default_config('cadence')``).
        pattern (str or list): Cadence pattern, e.g. ``'ABACAD'`` (ON = first letter), or bools.
        off_threshold (float): Hitsearch threshold for OFF scans. A lower threshold than
            the ON scans' makes the OFF veto stricter (seticore2 uses 5). Default: same as ON.
        method (str or EventSearch): Event search method (``'seticore'``, ``'hdbscan'`` or ``'track'``).
        method_kwargs (dict): Arguments for the event search method.
        db_out (str, optional): Optional ``.hitdb`` path to persist all scans' hit tables. Other
            observations already in the database are kept.
        overwrite_obs (bool): Replace a scan already in ``db_out``.
        data_check (bool, dict or None): measure each event in the OFF scans' data and reject it
            if it is there too (see check_events). A dict sets that function's options. None:
            on for ``'track'``, off for the other methods.
            Rejected events are kept in the result's ``rejected_events``.
        **find_et_kwargs: Passed to ``find_et`` (``gulp_size``, ``gpu_id``, ``verbose``, ...). Config
            overrides (``threshold``, ``max_dd``, ``set_values``, ...) apply to every scan, except
            that ``off_threshold`` sets the threshold of OFF scans.

    Returns:
        CadenceResult: Supports both ``events, scans = find_et_cadence(...)`` unpacking
        and rich methods (``.summary()``, ``.view_event()``, ``.find_events()``, ``.to_db()``).

    Raises:
        FileExistsError: If ``overwrite_obs`` is False and ``db_out`` already holds a scan.
        TypeError: If ``method_kwargs`` has an argument the event search method does not take.
        ValueError: If ``filename_out`` is given with more than one file, the pattern does not
            match the number of files (parse_cadence), ``method`` is unknown, the config is
            invalid, or two scans have the same basename (with ``db_out``).
    """
    from ..pipeline import find_et
    from ..processing.output.observations import check_existing_obs, check_unique_names, obs_id

    if find_et_kwargs.get('filename_out') is not None and len(filenames) > 1:
        raise ValueError(
            "find_et_cadence: passing a single filename_out would overwrite the same file on every scan; "
            "omit filename_out, pass db_out=, or write per-scan outputs from the returned scans."
        )

    # Find mistakes in the arguments now, not after searching every scan
    on_flags = parse_cadence(pattern, len(filenames))
    event_search = get_event_search(method, **(method_kwargs or {}))
    on_config, off_config, find_et_kwargs = on_off_configs(pipeline_config, off_threshold, find_et_kwargs)
    if db_out is not None:
        check_unique_names(filenames, obs_id, 'observation')
        check_existing_obs(db_out, filenames, overwrite_obs)

    resolved_config = None
    scans = []
    for fn, is_on in zip(filenames, on_flags):
        logger.info(f"find_et_cadence: {'ON ' if is_on else 'OFF'} {fn}")
        hb = find_et(fn, on_config if is_on else off_config, **find_et_kwargs)
        try:
            if resolved_config is None and is_on:
                resolved_config = hb.config
            scans.append(Scan.from_data_array(hb.hit_table, hb.data_array, is_on))
        finally:
            close = getattr(hb, 'close', None)
            if callable(close):
                close()

    events, rejected = search_events(scans, method=event_search, data_check=data_check)
    result = CadenceResult(events=events, scans=scans, pattern=pattern, method=method,
                           config=resolved_config if resolved_config is not None else on_config,
                           rejected_events=rejected)
    if db_out is not None:
        result.to_db(db_out, mode='a', overwrite=overwrite_obs)
    return result
