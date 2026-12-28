"""Scans of a cadence, and checks that they belong together."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd

from ..utils.log import get_logger

logger = get_logger('hyperseti.cadence')

if TYPE_CHECKING:
    from ..core.data_array import DataArray


@dataclass
class Scan:
    """ One scan in a cadence: its hit table and the metadata needed to compare scans """
    hits: pd.DataFrame
    tstart: float            # MJD of first sample
    tsamp: float             # s
    n_time: int
    fch1: float              # MHz, frequency of channel 0
    foff: float              # MHz
    n_chan: int
    is_on: bool
    source: str = ''
    filename: str = ''

    @property
    def duration(self) -> float:
        """Scan length, n_time * tsamp (s)."""
        return self.n_time * self.tsamp

    def resolve_path(self, data_dir: str | os.PathLike | None = None) -> str:
        """Return path to this scan's data file, looking in ``data_dir`` by basename if moved."""
        path = self.filename
        if data_dir is not None:
            candidate = os.path.join(os.fspath(data_dir), os.path.basename(path))
            if os.path.exists(candidate):
                path = candidate
        return path

    @classmethod
    def from_data_array(cls, hits: pd.DataFrame, data_array: DataArray, is_on: bool) -> Scan:
        """Build a Scan from a hit table and the (time, beam_id, frequency) data it came from.

        Args:
            hits (pd.DataFrame): hit table for this scan.
            data_array (DataArray): the scan's data; only its metadata is read (start
                time, time step, shape, frequency scale, attrs['source'], filename).
            is_on (bool): True for an ON (target) scan.

        Returns:
            Scan: the scan, with frequencies in MHz and tsamp in s.
        """
        ds = data_array
        return cls(hits=hits, tstart=ds.time.time_start.mjd, tsamp=ds.time.step.to('s').value,
                   n_time=ds.shape[0], fch1=ds.frequency.start.to('MHz').value,
                   foff=ds.frequency.step.to('MHz').value, n_chan=ds.shape[2], is_on=is_on,
                   source=str(ds.attrs.get('source', '')),
                   filename=ds._filename or ds.attrs.get('name', ''))


def parse_cadence(pattern: str | Sequence[bool], n_scans: int) -> list[bool]:
    """ ON/OFF flags from a pattern string ('ABACAD': ON = first letter) or list of bools

    Args:
        pattern (str or sequence of bool): pattern string, one letter per scan (scans
            with the first letter are ON), or one truthy (ON) / falsy (OFF) value per scan.
        n_scans (int): number of scans the pattern must describe.

    Returns:
        list of bool: True for each ON scan.

    Raises:
        ValueError: If the pattern does not have n_scans entries.
    """
    if isinstance(pattern, str):
        if len(pattern) != n_scans:
            raise ValueError(f"Cadence pattern '{pattern}' has {len(pattern)} entries for {n_scans} scans")
        return [c == pattern[0] for c in pattern]
    flags = [bool(x) for x in pattern]
    if len(flags) != n_scans:
        raise ValueError(f"Cadence pattern has {len(flags)} entries for {n_scans} scans")
    return flags


def check_cadence(scans: list[Scan], rtol: float = 1e-6) -> None:
    """ Check scans share a frequency setup and time resolution (as seticore requires)

    Differing n_time, several ON source names, or an OFF scan with the ON source name
    only log warnings.

    Args:
        scans (list of Scan): scans in time order (an empty list passes).
        rtol (float): relative tolerance for comparing foff and tsamp.

    Raises:
        ValueError: If a scan's foff or tsamp differs from the first scan's.
    """
    if not scans:
        return
    s0 = scans[0]
    for s in scans[1:]:
        for key in ('foff', 'tsamp'):
            # atol=0: foff is ~1e-6 MHz, so np.isclose's default atol (1e-8) would swamp rtol
            if not np.isclose(getattr(s, key), getattr(s0, key), rtol=rtol, atol=0):
                raise ValueError(f"Scan {s.filename}: {key}={getattr(s, key)} differs from {getattr(s0, key)}")
        if s.n_time != s0.n_time:
            logger.warning(f"Scan {s.filename}: n_time={s.n_time} differs from {s0.n_time}")
    on_sources = {s.source for s in scans if s.is_on and s.source}
    if len(on_sources) > 1:
        logger.warning(f"ON scans have different source names: {on_sources}")
    for s in scans:
        if not s.is_on and s.source and s.source in on_sources:
            logger.warning(f"OFF scan {s.filename} has the ON source name '{s.source}'")
