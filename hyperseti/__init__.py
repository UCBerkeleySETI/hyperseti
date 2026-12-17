from .log import update_levels, get_logger, set_log_level
from .gpu import HAS_CUPY
from .version import HYPERSETI_VERSION

__version__ = HYPERSETI_VERSION

if HAS_CUPY:
    from .pipeline import find_et
    from .hits import hitsearch
    from . import findET  # command-line utility
else:
    def __getattr__(name: str):
        if name in ('find_et', 'hitsearch', 'findET'):
            raise ImportError(
                f"CuPy is required for '{name}'. Install cupy on a CUDA-capable machine."
            )
        raise AttributeError(f"module 'hyperseti' has no attribute {name!r}")
