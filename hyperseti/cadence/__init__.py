""" Cadence (ON-OFF) event search

A cadence is a list of scans alternating between a target (ON) and other positions
(OFF), e.g. ABACAD. An *event* is a signal seen in every ON scan, along a consistent
drift path, and in no OFF scan.

Event search methods are pluggable. A method is a subclass of EventSearch that
implements find_events(scans) and is registered with @register_event_search:

    @register_event_search
    class MyEventSearch(EventSearch):
        name = 'mine'
        def __init__(self, my_param=1.0):
            self.my_param = my_param
        def find_events(self, scans):
            ...   # return a DataFrame as described in EventSearch.find_events
            return events

and is then selected by name: find_et_cadence(..., method='mine', method_kwargs={...}).

Bundled methods:
    'seticore': the seticore / seticore2 algorithm (find_events.cpp), see SeticoreEventSearch.
    'hdbscan': HDBSCAN track, comb, and property clustering with midpoint-frequency
               matching, see HDBSCANEventSearch.
"""
from __future__ import annotations

from .base import EVENT_SEARCH_METHODS, EventSearch, find_events, get_event_search, register_event_search
from .hdbscan import HDBSCANEventSearch
from .result import CadenceResult
from .run import find_et_cadence, run_cadence
from .scan import Scan, check_cadence, parse_cadence
from .seticore import SeticoreEventSearch

__all__ = [
    'EVENT_SEARCH_METHODS', 'EventSearch', 'find_events', 'get_event_search', 'register_event_search',
    'HDBSCANEventSearch', 'CadenceResult', 'find_et_cadence', 'run_cadence', 'Scan', 'check_cadence',
    'parse_cadence', 'SeticoreEventSearch',
]

_CLUSTER_EXPORTS = {'midpoint_frequency_diff', 'find_frequency_combs', 'prefilter_candidates'}


def __getattr__(name: str):
    """Lazy re-export of clustering utilities so importing cadence stays light."""
    if name in _CLUSTER_EXPORTS:
        from . import cluster
        return getattr(cluster, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
