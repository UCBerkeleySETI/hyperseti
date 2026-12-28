"""``find_et``: search one observation from start to finish."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import logbook
import pandas as pd
import yaml

from ..config import check_config_files, none_if_auto, resolve_config
from ..core.data_array import DataArray
from ..io.load_data import load_data
from ..observation.barycentric import add_rest_frame, check_rest_frame
from ..processing.classification import classify_hits
from ..processing.hitsearch import init_comb_columns
from ..processing.output import HIT_DATABASE_TYPES, stamps_filename, write_hit_output
from ..processing.output.write import _beside_output, _check_new_observation, _observation_name, _output_type
from ..processing.screening import screen_hits
from ..utils.gpu import as_gpu_list, require_cupy
from ..utils.log import (FILE_LOG_FORMAT, get_logger, get_stage_logger, restore_pipeline_log_levels,
                         set_pipeline_log_level)
from ..utils.timing import timeme
from ..version import HYPERSETI_VERSION
from ..viz import HitBrowser
from .gulp_pipeline import _comb_blanking_active
from .runtime_config import _KEEP, _plan_search
from .workers import _search_on_gpus

proglog = get_logger('find_et')
log_classification = get_stage_logger('find_et', 'classification')
log_screening = get_stage_logger('find_et', 'screening')
log_out = get_stage_logger('find_et', 'output')

if TYPE_CHECKING:
    import setigen as stg


def _classify(hits: pd.DataFrame, conf: dict, telescope: str | int | None) -> pd.DataFrame:
    """Group and label hits as the ``classification`` config section says."""
    if not conf.get('enabled', False):
        return hits
    hits = classify_hits(
        hits,
        catalogs=conf.get('catalogs', 'satellites'),
        telescope=telescope,
        drift_tol=float(conf.get('drift_tol', 0.05)),
        comb_gap_mhz=float(conf.get('comb_gap_mhz', 1.0)),
        sparse_gap_khz=float(conf.get('sparse_gap_khz', 50.0)),
        spacing_tol_hz=float(conf.get('spacing_tol_hz', 15.0)),
    ).reset_index(drop=True)
    n_components = int(hits['component_id'].nunique()) if len(hits) > 0 else 0
    n_known = int((hits['rfi_source'] != '').sum()) if len(hits) > 0 else 0
    log_classification.info(f"{len(hits)} hits in {n_components} components ({n_known} matched known carriers)")
    return hits


def _screen(hits: pd.DataFrame, conf: dict, telescope: str | int | None) -> pd.DataFrame:
    """Apply the RFI screening rules of the ``screening`` config section."""
    if not (conf.get('enabled', False) and conf.get('rules')):
        return hits
    n_before = len(hits)
    hits = screen_hits(
        hits, conf['rules'], telescope=telescope,
        drop=bool(conf.get('drop', False)),
        reject_nan=bool(conf.get('reject_nan', True)),
    ).reset_index(drop=True)
    n_pass = int(hits['screen_pass'].sum()) if 'screen_pass' in hits.columns else len(hits)
    log_screening.info(f"{n_pass}/{n_before} hits pass")
    return hits


@timeme
def find_et(filename: str | os.PathLike | DataArray | stg.Frame,
            pipeline_config: dict | str | None = None,
            filename_out: str | None = None,
            filetype_out: str | None = None,
            gulp_size: int | str = 'auto',
            n_overlap: int | str | None = _KEEP,
            sort_hits: bool = True,
            log_config: bool = False,
            log_output: bool | str | os.PathLike = False,
            gpu_id: int | str | list[int] = 0,
            prefetch: bool = True,
            obs_id: str | None = None,
            overwrite_obs: bool | None = _KEEP,
            max_dd: float | None = None,
            threshold: float | None = None,
            plan: str | None = None,
            n_boxcar: int | None = None,
            classification: str | dict | list | bool | None = _KEEP,
            screening: str | dict | None = _KEEP,
            verbose: bool = True,
            set_values: dict | None = None,
            **overrides) -> HitBrowser:
    """Find ET across all frequency gulps in an input observation.

    Args:
        filename (str, DataArray or setigen.Frame): input data.
        pipeline_config (dict, str or None): search options: a dict, a YAML file path, or a
            preset name ('standard', 'cadence', 'gbt', 'wideband'). Missing keys take the
            defaults in hyperseti.config.DEFAULT_CONFIG (the 'standard' preset).
        filename_out (str): optional output file (.csv, .dat, .hits, .stamps.h5, else a hit database).
            With ``output.stamps.enabled``, per-hit cutouts also go to ``<stem>.stamps.h5``.
        filetype_out (str): override the output type ('csv', 'dat', 'hits', 'stamps', 'hitdb').
        gulp_size (int or 'auto'): channels per gulp. 'auto' picks min(nfpc // 4, 2**18) when the
            coarse-channel width is known (nudged up slightly for non-zero overlap so coarse
            channels are covered without a redundant tail gulp), else 2**18. Gulps never straddle
            a coarse channel.
        n_overlap (int or 'auto'): channels of overlap between gulps inside a coarse channel.
            'auto' (default, or pipeline.n_overlap in the config) is enough for any signal
            within the drift range to lie wholly inside one gulp; hits are kept only by the
            gulp holding the midpoint of their drift path.
        sort_hits (bool): sort hits by descending S/N.
        log_config (bool): save the resolved config next to filename_out (.yaml).
        log_output (bool or str): log to a file (path, or next to filename_out).
        gpu_id (int, list of int, or 'a,b'): GPU(s). With several GPUs, gulps are split
            between one worker process per GPU (input must be a file path).
        prefetch (bool): read the next gulp in a background thread while searching.
        obs_id (str): observation name when writing a hit database (default: file basename).
        overwrite_obs (bool): replace an existing obs_id in a hit database. Left out (or
            None), ``output.hit_database.overwrite_obs`` in the config decides (default True).
        max_dd (float): Override for the maximum drift rate (Hz/s).
        threshold (float): Override for the S/N threshold.
        plan (str): Override for the dedoppler plan ('hybrid', 'stepped' or 'optimal').
        n_boxcar (int): Override for the number of boxcar trials (1 switches
            ``hitsearch.boxcar_search`` off).
        screening (str, dict or None): Screening rules to apply (a rule-set name, or a
            dict with ``rules`` and optional ``drop``), or ``None`` to switch screening
            off. Left out, the value in pipeline_config is kept. ``None`` for max_dd,
            threshold, plan and n_boxcar likewise keeps the configured value.
        verbose (bool): emit per-gulp progress logs (False for quiet runs).
        set_values (dict): config values to set by dotted key, applied after the other
            overrides, e.g. ``{'preprocess.flagging.sk.n_sigma_upper': 8}``.
        ``**overrides``: Any other flat config override accepted by default_config,
            e.g. ``min_dd``, ``kernel``, ``apply_smearing_corr``, ``n_blank``.

    Returns:
        HitBrowser: HitBrowser pairing the input DataArray with the detected hits DataFrame.

    Raises:
        ValueError: If an override name is unknown, a rule set, catalog or flag file named
            in the config cannot be loaded, ``log_output=True`` or ``log_config=True``
            is given without ``filename_out``, or the gulp overlap is half the gulp size
            or more.
        FileExistsError: If ``filename_out`` is a hit database that already holds the
            observation and ``overwrite_obs`` is off (checked before the search).
    """
    require_cupy("find_et")
    # None means "keep the config value" for these, so only pass the ones given
    named = {'max_dd': max_dd, 'threshold': threshold, 'plan': plan, 'n_boxcar': n_boxcar}
    overrides.update({k: v for k, v in named.items() if v is not None})
    if classification is not _KEEP:
        overrides['classification'] = classification
    if screening is not _KEEP:
        overrides['screening'] = screening
    config = resolve_config(pipeline_config, set_values=set_values, **overrides)
    # Find mistakes in rule files, catalogs and output options now, not after a long search
    check_config_files(config)
    output_type = _output_type(filename_out, filetype_out) if filename_out is not None else None
    if overwrite_obs is _KEEP or overwrite_obs is None:
        overwrite_obs = bool(config['output']['hit_database'].get('overwrite_obs', True))

    prev_pipeline_levels = None
    log_to_file = None
    logfile_out = None
    ds = None
    opened_ds = False
    try:
        if not verbose:
            prev_pipeline_levels = set_pipeline_log_level(logbook.WARNING)

        if log_output:
            if isinstance(log_output, (str, os.PathLike)):
                logfile_out = os.fspath(log_output)
            elif filename_out is not None:
                logfile_out = _beside_output(filename_out, '.log')
            else:
                raise ValueError("find_et: log_output=True requires filename_out or a log filename")
            log_to_file = logbook.FileHandler(logfile_out, bubble=True)
            log_to_file.format_string = FILE_LOG_FORMAT
            log_to_file.push_application()

        proglog.info(f"hyperseti version {HYPERSETI_VERSION}")

        ds = load_data(filename)
        opened_ds = not isinstance(filename, DataArray)
        input_path = os.fspath(filename) if isinstance(filename, (str, os.PathLike)) else None
        if output_type in HIT_DATABASE_TYPES and not overwrite_obs:
            _check_new_observation(filename_out, _observation_name(ds, obs_id, input_path))
        config, gulps = _plan_search(ds, config, gulp_size, n_overlap)

        if log_config:
            if filename_out is None:
                raise ValueError("find_et: log_config=True requires filename_out")
            config_out = _beside_output(filename_out, '.yaml')
            with open(config_out, 'w') as yaml_out:
                yaml.safe_dump(config, yaml_out, sort_keys=False)

        dframe = _search_on_gpus(ds, input_path, gulps, config, as_gpu_list(gpu_id), prefetch)
        if _comb_blanking_active(config):
            init_comb_columns(dframe)
        if sort_hits:
            dframe = dframe.sort_values('snr', ascending=False).reset_index(drop=True)

        cfg_telescope = none_if_auto(config['observation'].get('telescope'))
        telescope = ds.attrs.get('telescope_id') if cfg_telescope is None else cfg_telescope
        dframe = _classify(dframe, config.get('classification') or {}, telescope)
        dframe = _screen(dframe, config.get('screening') or {}, telescope)

        # f_corrected: f_start in output.rest_frame (one correction for the observation)
        add_rest_frame(dframe, ds, check_rest_frame(config['output'].get('rest_frame', 'barycentric')),
                       telescope=cfg_telescope)

        if filename_out is not None:
            ftype = write_hit_output(dframe, filename_out, ds, config, filetype_out=output_type, obs_id=obs_id,
                                     input_filename=input_path, overwrite_obs=overwrite_obs)
            log_out.info(f"Wrote {len(dframe)} hits to {filename_out} ({ftype})")
            if config['output']['stamps'].get('enabled') and ftype != 'stamps':
                stamps_out = stamps_filename(filename_out)
                write_hit_output(dframe, stamps_out, ds, config, filetype_out='stamps')
                log_out.info(f"Wrote stamps to {stamps_out}")

        if log_config:
            log_out.info(f"Wrote runtime config to {config_out}")

        if log_output:
            log_out.info(f"Output logged to {logfile_out}")

        return HitBrowser(ds, dframe, config=config)
    except Exception:
        if opened_ds and ds is not None:
            ds.close()
        raise
    finally:
        if prev_pipeline_levels is not None:
            restore_pipeline_log_levels(prev_pipeline_levels)
        if log_to_file is not None:
            log_to_file.pop_application()
            log_to_file.close()
