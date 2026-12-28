"""File input/output: data loaders, configuration, and hit table writers and readers.

Submodules are imported lazily on first attribute access (PEP 562) so importing
``hyperseti.io`` or one helper does not eagerly load HDF5, Cap'n Proto, or coordinates.
"""
from __future__ import annotations

import importlib

# Pre-bind the two public functions whose names match leaf submodules so
# importing hyperseti.io.load_data / load_config later cannot shadow them.
from .load_config import load_config
from .load_data import load_data

_LAZY = {
    'from_h5': ('.hdf5', 'from_h5'),
    'from_fil': ('.filterbank', 'from_fil'),
    'from_setigen': ('.setigen', 'from_setigen'),
    'from_metadata': ('..core.data_array', 'from_metadata'),
    'DataArray': ('..core.data_array', 'DataArray'),
    'default_config': ('..config', 'default_config'),
    'resolve_config': ('..config', 'resolve_config'),
    'CONFIG_PRESETS': ('..config', 'CONFIG_PRESETS'),
    'write_dat': ('.hit_writers', 'write_dat'),
    'write_hits_capnp': ('.hit_writers', 'write_hits_capnp'),
    'read_hits_capnp': ('.hit_writers', 'read_hits_capnp'),
    'incoherent_power': ('.hit_writers', 'incoherent_power'),
    'write_stamps': ('.stamps', 'write_stamps'),
    'read_stamps': ('.stamps', 'read_stamps'),
    'HitDatabase': ('.hit_db', 'HitDatabase'),
}

__all__ = ['load_data', 'load_config', *_LAZY]


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'hyperseti.io' has no attribute {name!r}")
    module = importlib.import_module(target[0], __name__)
    value = getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
