"""Pytest configuration: skip the GPU-only test modules on machines without CuPy and a GPU.

The modules below import CuPy (directly or through GPU-only hyperseti functions) when they
are collected, so without a GPU they are left out rather than reported as errors. The rest
of the suite (hit tables, I/O, plotting, cadence logic, config) runs on the CPU.
"""
from hyperseti.gpu import HAS_CUPY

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
