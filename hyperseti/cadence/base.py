"""Event search methods: the ``EventSearch`` interface, the registry and ``find_events``."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import pandas as pd

from .scan import Scan, check_cadence

EVENT_SEARCH_METHODS = {}


class EventSearch(ABC):
    """ Abstract base class for cadence event search methods

    Contract for subclasses:
        name (str): registry name (class attribute), used by find_et_cadence(method=...)
        find_events(scans) -> DataFrame: pure function of the scans' hit tables and
            metadata; it must not read data files, so methods run anywhere a hit table does.
        data_check_default (bool): whether find_et_cadence and the other functions that can
            read the data run check_events() on this method's events by default.
    The returned DataFrame has one row per (event, ON scan) and at least the columns in
    EVENT_COLUMNS, plus the matched hit's columns; it is empty (with those columns) when
    there are no events. empty_events() builds that.
    """
    name = None
    data_check_default = False
    EVENT_COLUMNS = ('event_id', 'scan_idx', 'filename')
    _FLOAT_COLUMNS = frozenset({'f_start', 'f_end', 'drift_rate', 'snr', 'ddsk', 'hit_sk', 'blk_sk',
                                't_mid', 'f_mid'})

    @abstractmethod
    def find_events(self, scans: list[Scan]) -> pd.DataFrame:
        """ Find events in a cadence

        Args:
            scans (list of Scan): scans in time order

        Returns:
            events (pd.DataFrame): one row per (event, ON scan), with columns
                event_id, scan_idx, filename, plus the matched hit's columns.
                Empty DataFrame if no events.
        """

    @classmethod
    def empty_events(cls, extra_columns: Sequence[str] = ()) -> pd.DataFrame:
        """ Empty events table with the required columns

        Args:
            extra_columns (sequence of str): columns to add after EVENT_COLUMNS.

        Returns:
            pd.DataFrame: empty table with appropriate dtypes ('filename' object,
            float columns float64, integer index/count columns int64).
        """
        cols = {}
        for c in tuple(cls.EVENT_COLUMNS) + tuple(extra_columns):
            if c == 'filename':
                dtype = 'object'
            elif c in cls._FLOAT_COLUMNS:
                dtype = 'float64'
            else:
                dtype = 'int64'
            cols[c] = pd.Series([], dtype=dtype)
        return pd.DataFrame(cols)


def register_event_search(cls: type[EventSearch]) -> type[EventSearch]:
    """ Class decorator: register an EventSearch subclass under cls.name

    A class registered under an existing name replaces the earlier one.

    Args:
        cls (type): EventSearch subclass with a ``name`` class attribute.

    Returns:
        type: cls, unchanged.

    Raises:
        ValueError: If cls.name is empty or None.
    """
    if not cls.name:
        raise ValueError("EventSearch subclasses need a name")
    EVENT_SEARCH_METHODS[cls.name] = cls
    return cls


def get_event_search(method: str | EventSearch = 'seticore', **kwargs) -> EventSearch:
    """ Return an EventSearch instance, by name or as-is

    Args:
        method (str or EventSearch): registered method name (see EVENT_SEARCH_METHODS),
            or an EventSearch instance, which is returned unchanged.
        **kwargs: constructor arguments for a method given by name (ignored for an
            instance).

    Returns:
        EventSearch: the event search instance.

    Raises:
        ValueError: If method is a name that is not registered.
    """
    if isinstance(method, EventSearch):
        return method
    if method not in EVENT_SEARCH_METHODS:
        raise ValueError(f"Unknown event search method '{method}'. Registered: {sorted(EVENT_SEARCH_METHODS)}")
    return EVENT_SEARCH_METHODS[method](**kwargs)


def find_events(scans: list[Scan], method: str | EventSearch = 'seticore', **kwargs) -> pd.DataFrame:
    """ Run an event search method on a list of Scans

    Args:
        scans (list of Scan): scans in time order (checked with check_cadence).
        method (str or EventSearch): registered method name ('seticore', 'hdbscan', 'track', ...)
            or an EventSearch instance.
        **kwargs: constructor arguments for the method (see get_event_search).

    Returns:
        pd.DataFrame: events table (see EventSearch.find_events).

    Raises:
        ValueError: If the scans are inconsistent (check_cadence) or the method is unknown.
    """
    check_cadence(scans)
    return get_event_search(method, **kwargs).find_events(scans)
