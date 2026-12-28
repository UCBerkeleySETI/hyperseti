""" Preflag frequency ranges: known-bad bands from the config or from flag files

``preprocess.preflag`` lists channels that are bad before any data are looked at. Besides
the coarse-channel edges (``blanking.edge_channel_mask``), it takes frequency ranges:

* ``ranges``: inline, ``[{f_lo: MHz, f_hi: MHz, name: str}, ...]``;
* ``file``: a flag file, or a list of them. Each is a path to a YAML file
  (``{telescope: ..., ranges: [...]}``, or just the list) or a CSV file with the header
  ``f_lo,f_hi,name``, or the name of a list bundled in ``hyperseti/flags/``
  (``gbt_known_rfi``).

The keys are the band keys of the screening rules (``f_lo``, ``f_hi``, ``name``), so one
list of known RFI can drive both. A range flags every channel whose frequency interval
(centre +- half a channel) overlaps ``[f_lo, f_hi]``. Flagged channels are left out of the
normalization statistics and zeroed afterwards, exactly like the edges.
"""
from __future__ import annotations

import csv
import functools
import os
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from .utils.gpu import array_module

if TYPE_CHECKING:
    from .core.data_array import DataArray

FLAGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'flags')


def bundled_flag_files() -> list[str]:
    """Names of the flag lists bundled in ``hyperseti/flags/`` (without ``.yaml``)."""
    return sorted(f[:-5] for f in os.listdir(FLAGS_DIR) if f.endswith('.yaml'))


def _check_range(rng: Any, where: str) -> dict:
    """Validate one range and return it as ``{'f_lo', 'f_hi', 'name'}`` (floats in MHz)."""
    if not isinstance(rng, dict):
        raise ValueError(f"{where}: a range must be a mapping with f_lo and f_hi, got {rng!r}")
    unknown = sorted(set(rng) - {'f_lo', 'f_hi', 'name'})
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown} (valid: f_lo, f_hi, name)")
    try:
        f_lo, f_hi = float(rng['f_lo']), float(rng['f_hi'])
    except KeyError as e:
        raise ValueError(f"{where}: a range needs f_lo and f_hi (MHz), got {rng!r}") from e
    except (TypeError, ValueError) as e:
        raise ValueError(f"{where}: f_lo and f_hi must be numbers (MHz), got {rng!r}") from e
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)) or f_lo > f_hi:
        raise ValueError(f"{where}: need finite f_lo <= f_hi, got f_lo={f_lo}, f_hi={f_hi}")
    return {'f_lo': f_lo, 'f_hi': f_hi, 'name': str(rng.get('name', ''))}


def check_ranges(ranges: list | None, where: str = 'preflag.ranges') -> list[dict]:
    """Validate a list of ranges.

    Args:
        ranges (list of dict or None): ``[{f_lo, f_hi, name}, ...]`` in MHz.
        where (str): Name used in error messages.

    Returns:
        list of dict: The ranges, with float ``f_lo`` / ``f_hi`` and str ``name``.

    Raises:
        ValueError: A range is not a mapping, lacks ``f_lo`` / ``f_hi``, has unknown keys,
            or has ``f_lo > f_hi``.
    """
    if ranges is None:
        return []
    if not isinstance(ranges, (list, tuple)):
        raise ValueError(f"{where} must be a list of ranges, got {type(ranges).__name__}")
    return [_check_range(r, f"{where}[{i}]") for i, r in enumerate(ranges)]


def _resolve_path(spec: str | os.PathLike) -> str:
    """Path of a flag file: an existing path, else a bundled list name."""
    path = os.fspath(spec)
    if os.path.exists(path):
        return os.path.abspath(path)
    bundled = os.path.join(FLAGS_DIR, path if path.endswith('.yaml') else path + '.yaml')
    if os.path.exists(bundled):
        return bundled
    raise FileNotFoundError(f"Flag file '{spec}' not found (bundled: {bundled_flag_files()})")


@functools.lru_cache(maxsize=32)
def _load_file(path: str, mtime: float) -> tuple[dict, ...]:
    """Ranges of one flag file (cached per path and modification time)."""
    if path.lower().endswith('.csv'):
        with open(path, newline='', encoding='utf-8-sig') as fh:   # Excel writes a byte-order mark
            rows = [r for r in csv.DictReader(fh)]
        rows = [{k.strip(): v.strip() for k, v in r.items() if k is not None and v not in (None, '')}
                for r in rows]
        return tuple(check_ranges(rows, where=path))
    with open(path) as fh:
        doc = yaml.safe_load(fh)
    ranges = doc.get('ranges') if isinstance(doc, dict) else doc
    return tuple(check_ranges(ranges, where=path))


def load_flag_file(spec: str | os.PathLike) -> list[dict]:
    """Load the ranges of a flag file.

    Args:
        spec (str or PathLike): Path to a YAML or CSV flag file, or the name of a bundled
            list (``bundled_flag_files()``).

    Returns:
        list of dict: ``[{'f_lo', 'f_hi', 'name'}, ...]`` in MHz.

    Raises:
        FileNotFoundError: Neither a file nor a bundled list.
        ValueError: A range in the file is invalid.
    """
    path = _resolve_path(spec)
    return [dict(r) for r in _load_file(path, os.path.getmtime(path))]


def preflag_ranges(conf: dict) -> list[dict]:
    """All frequency ranges of a ``preprocess.preflag`` config node: ``file`` then ``ranges``.

    Args:
        conf (dict): The ``preprocess.preflag`` node (``file``: name, path, list or None;
            ``ranges``: list or None).

    Returns:
        list of dict: ``[{'f_lo', 'f_hi', 'name'}, ...]`` in MHz (empty if none).

    Raises:
        FileNotFoundError, ValueError: from load_flag_file / check_ranges.
    """
    files = conf.get('file')
    if files is None:
        files = []
    elif not isinstance(files, (list, tuple)):
        files = [files]
    out = []
    for spec in files:
        out.extend(load_flag_file(spec))
    out.extend(check_ranges(conf.get('ranges')))
    return out


def range_channel_mask(data_array: DataArray, ranges: list[dict]) -> np.ndarray:
    """1D boolean mask (True = flagged) of the channels of ``data_array`` in ``ranges``.

    A channel is flagged when its interval, centre +- half a channel width, overlaps
    ``[f_lo, f_hi]``. Works for either sign of the channel width.

    Args:
        data_array (DataArray): Data (or a gulp of it); the last axis is frequency.
        ranges (list of dict): ``[{'f_lo', 'f_hi', ...}, ...]`` in MHz.

    Returns:
        np.ndarray or cp.ndarray: Boolean mask with one entry per channel, on the data's
        backend.
    """
    xp = array_module(data_array.data)
    n_chan = data_array.data.shape[-1]
    mask = np.zeros(n_chan, dtype=bool)
    if ranges and n_chan > 0:
        f0 = float(data_array.frequency.start.to('MHz').value)
        df = float(data_array.frequency.step.to('MHz').value)
        half = 0.5 * abs(df)
        for rng in ranges:
            # Channels whose centre lies in [f_lo - half, f_hi + half]
            lo, hi = (rng['f_lo'] - half - f0) / df, (rng['f_hi'] + half - f0) / df
            c_lo, c_hi = min(lo, hi), max(lo, hi)
            i0 = max(int(np.ceil(c_lo - 1e-9)), 0)
            i1 = min(int(np.floor(c_hi + 1e-9)), n_chan - 1)
            if i0 <= i1:
                mask[i0:i1 + 1] = True
    return mask if xp is np else xp.asarray(mask)


__all__ = ['FLAGS_DIR', 'bundled_flag_files', 'check_ranges', 'load_flag_file', 'preflag_ranges',
           'range_channel_mask']
