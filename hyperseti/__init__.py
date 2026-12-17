from .log import update_levels, get_logger, set_log_level
from .gpu import HAS_CUPY
from .version import HYPERSETI_VERSION

from .data_array import DataArray, from_metadata, split_metadata
from .io import load_data, from_h5, from_fil
from .io.hit_db import HitDatabase
from .hit_browser import HitBrowser
from .plotting import imshow_waterfall, imshow_dedopp, overlay_hits, plot_event
from .screening import screen_hits, describe_flags
from .cadence import find_events, find_et_cadence

__version__ = HYPERSETI_VERSION

if HAS_CUPY:
    from .pipeline import find_et
    from .hits import hitsearch
    from . import findET  # command-line utility
else:
    def __getattr__(name: str):
        if name in ('find_et', 'hitsearch', 'findET'):
            raise ImportError(
                f"CuPy is required for '{name}'. On a CUDA-capable machine, install a matching "
                f"CuPy wheel (e.g. 'pip install hyperseti[cuda12]' or 'conda install -c conda-forge cupy')."
            )
        raise AttributeError(f"module 'hyperseti' has no attribute {name!r}")
