""" hyperseti: GPU-accelerated narrowband technosignature search

Public names are imported on first use (PEP 562), so `import hyperseti` stays fast and the
search path does not load plotting or clustering libraries it doesn't need.
"""
import importlib
import sys
import types

from .utils.log import update_levels, get_logger, get_stage_logger, set_log_level
from .utils.gpu import HAS_CUPY
from .version import HYPERSETI_VERSION

__version__ = HYPERSETI_VERSION

# name -> (module, attribute or None for the module itself)
_LAZY = {
    'DataArray': ('.core.data_array', 'DataArray'),
    'from_metadata': ('.core.data_array', 'from_metadata'),
    'split_metadata': ('.core.data_array', 'split_metadata'),
    'load_data': ('.io.load_data', 'load_data'),
    'from_h5': ('.io.hdf5', 'from_h5'),
    'from_fil': ('.io.filterbank', 'from_fil'),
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
    'from_setigen': ('.io.setigen', 'from_setigen'),
    'load_config': ('.config', 'load_config'),
    'default_config': ('.config', 'default_config'),
    'resolve_config': ('.config', 'resolve_config'),
    'CONFIG_PRESETS': ('.config', 'CONFIG_PRESETS'),
    'normalize': ('.normalize', 'normalize'),
    'apply_boxcar': ('.utils.filter', 'apply_boxcar'),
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
    'detect_comb_period': ('.comb', 'detect_comb_period'),
    'harvest_comb_teeth': ('.comb', 'harvest_comb_teeth'),
    'group_components': ('.classify', 'group_components'),
    'classify_signals': ('.classify', 'classify_signals'),
    'identify_rfi_sources': ('.classify', 'identify_rfi_sources'),
    'classify_hits': ('.classify', 'classify_hits'),
    'load_catalog': ('.classify', 'load_catalog'),
    'SIGNAL_CLASSES': ('.classify', 'SIGNAL_CLASSES'),
}
_GPU_ONLY = {
    'find_et': ('.pipeline', 'find_et'),
    'find_et_batch': ('.survey', 'find_et_batch'),
    'hitsearch': ('.hits', 'hitsearch'),
    'findET': ('.findET', None),
}

# Without CuPy the GPU-only names cannot be imported, so `from hyperseti import *` leaves them out
__all__ = ['update_levels', 'get_logger', 'get_stage_logger', 'set_log_level', 'HAS_CUPY', 'HYPERSETI_VERSION',
           *_LAZY, *(_GPU_ONLY if HAS_CUPY else ())]


def __getattr__(name: str):
    if name in _GPU_ONLY and not HAS_CUPY:
        from .utils.gpu import require_cupy
        require_cupy(f"'{name}'")
    target = _LAZY.get(name) or _GPU_ONLY.get(name)
    if target is None:
        raise AttributeError(f"module 'hyperseti' has no attribute {name!r}")
    module = importlib.import_module(target[0], __name__)
    value = module if target[1] is None else getattr(module, target[1])
    globals()[name] = value
    return value


class _Package(types.ModuleType):
    """Package module type that keeps public functions bound over same-named submodules.

    The import system binds each loaded submodule as an attribute of its parent package, so
    once ``hyperseti.normalize`` (the module) is imported, e.g. by ``find_et``, the attribute
    ``hyperseti.normalize`` would become the module and shadow the ``normalize`` function.
    """

    def __setattr__(self, name: str, value) -> None:
        target = _LAZY.get(name) or _GPU_ONLY.get(name)
        if (isinstance(value, types.ModuleType) and target is not None and target[1] is not None
                and value.__name__ == __name__ + target[0]):
            # Bind the function the lazy table names, not the module carrying it
            value = getattr(value, target[1])
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package


def __dir__():
    return sorted(set(globals()) | set(__all__) | set(_GPU_ONLY))
