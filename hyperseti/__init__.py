""" hyperseti: GPU-accelerated narrowband technosignature search

Public names are imported on first use (PEP 562), so `import hyperseti` stays fast and the
search path does not load plotting or clustering libraries it doesn't need.
"""
import importlib

from .log import update_levels, get_logger, set_log_level
from .gpu import HAS_CUPY
from .version import HYPERSETI_VERSION

__version__ = HYPERSETI_VERSION

# name -> (module, attribute or None for the module itself)
_LAZY = {
    'DataArray': ('.data_array', 'DataArray'),
    'from_metadata': ('.data_array', 'from_metadata'),
    'split_metadata': ('.data_array', 'split_metadata'),
    'load_data': ('.io', 'load_data'),
    'from_h5': ('.io', 'from_h5'),
    'from_fil': ('.io', 'from_fil'),
    'HitDatabase': ('.io.hit_db', 'HitDatabase'),
    'HitBrowser': ('.hit_browser', 'HitBrowser'),
    'imshow_waterfall': ('.plotting', 'imshow_waterfall'),
    'imshow_dedopp': ('.plotting', 'imshow_dedopp'),
    'overlay_hits': ('.plotting', 'overlay_hits'),
    'plot_event': ('.plotting', 'plot_event'),
    'screen_hits': ('.screening', 'screen_hits'),
    'describe_flags': ('.screening', 'describe_flags'),
    'find_events': ('.cadence', 'find_events'),
    'find_et_cadence': ('.cadence', 'find_et_cadence'),
    'from_setigen': ('.io', 'from_setigen'),
    'load_config': ('.io', 'load_config'),
    'default_config': ('.io', 'default_config'),
    'resolve_config': ('.io', 'resolve_config'),
    'CONFIG_PRESETS': ('.io', 'CONFIG_PRESETS'),
    'normalize': ('.normalize', 'normalize'),
    'apply_boxcar': ('.filter', 'apply_boxcar'),
    'plot_spectrum': ('.plotting', 'plot_spectrum'),
    'plot_hits': ('.plotting', 'plot_hits'),
    'plot_hit_summary': ('.plotting', 'plot_hit_summary'),
    'plot_screening_summary': ('.plotting', 'plot_screening_summary'),
    'plot_cadence_diagnostics': ('.plotting', 'plot_cadence_diagnostics'),
    'plot_waterfall_and_dedopp': ('.plotting', 'plot_waterfall_and_dedopp'),
    'Scan': ('.cadence', 'Scan'),
    'CadenceResult': ('.cadence', 'CadenceResult'),
    'SeticoreEventSearch': ('.cadence', 'SeticoreEventSearch'),
    'HDBSCANEventSearch': ('.cadence', 'HDBSCANEventSearch'),
    'DEFAULT_CONFIG': ('.config', 'DEFAULT_CONFIG'),
    'merge_config': ('.config', 'merge_config'),
}
_GPU_ONLY = {
    'find_et': ('.pipeline', 'find_et'),
    'find_et_batch': ('.survey', 'find_et_batch'),
    'hitsearch': ('.hits', 'hitsearch'),
    'findET': ('.findET', None),
}

__all__ = ['update_levels', 'get_logger', 'set_log_level', 'HAS_CUPY', 'HYPERSETI_VERSION',
           *_LAZY, *_GPU_ONLY]


def __getattr__(name: str):
    if name in _GPU_ONLY and not HAS_CUPY:
        raise ImportError(
            f"CuPy is required for '{name}'. On a CUDA-capable machine, install a matching "
            f"CuPy wheel (e.g. 'pip install hyperseti[cuda12]' or 'conda install -c conda-forge cupy')."
        )
    target = _LAZY.get(name) or _GPU_ONLY.get(name)
    if target is None:
        raise AttributeError(f"module 'hyperseti' has no attribute {name!r}")
    module = importlib.import_module(target[0], __name__)
    value = module if target[1] is None else getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
