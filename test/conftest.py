"""Pytest configuration: skip the GPU-only test modules on machines without CuPy and a GPU.

The modules below import CuPy (directly or through GPU-only hyperseti functions) when they
are collected, so without a GPU they are left out rather than reported as errors. The rest
of the suite (hit tables, I/O, plotting, cadence logic, config) runs on the CPU.
"""
import pytest

from hyperseti.utils.gpu import HAS_CUPY

GPU_ONLY_MODULES = [
    "test_blanking.py",
    "test_bugfixes_all_phases.py",
    "test_dedoppler.py",
    "test_dedoppler_plan.py",
    "test_dedoppler_rounding.py",
    "test_extent.py",
    "test_hit_browser.py",
    "test_hyperseti.py",
    "test_kernel_edges.py",
    "test_kernel_manager.py",
    "test_kurtosis.py",
    "test_multibeam.py",
    "test_new_features.py",
    "test_normalize.py",
    "test_peak_kernel.py",
    "test_pipeline.py",
    "test_plotting.py",
    "test_smear_corr_kernel.py",
    "test_tsdat.py",
    "test_utils.py",
    "test_with_voyager.py",
]

# Read by pytest during collection: paths relative to this directory
collect_ignore = [] if HAS_CUPY else GPU_ONLY_MODULES


@pytest.fixture(autouse=True)
def restore_log_levels():
    """Undo log level changes, so that a test never depends on which tests ran before it."""
    from hyperseti.utils import log

    state = {name: getattr(log, name) for name in ('_default_level', '_level_explicitly_set', '_debug_names')}
    levels = {logger: logger.level for logger in log._loggers.values()}
    yield
    for name, value in state.items():
        setattr(log, name, value)
    for logger in log._loggers.values():
        logger.level = levels.get(logger, log._initial_level_for(logger.name))
