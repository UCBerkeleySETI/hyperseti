"""Regression tests for bugs found while writing the docs/usage notebooks.

1. ``hyperseti.normalize`` became a submodule, not the function, once the pipeline was imported.
2. ``inject_signals`` failed on signals that mix keys (channel/f_start, width/no width).
3. ``plot_recovery`` crashed on 0 % or 100 % cells (Wilson bounds rounding past p).
4. ``check_gulp_size`` warned on every run with the automatic gulp overlap.
"""
import importlib
import pkgutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')

import logbook
import numpy as np
import pandas as pd
import pytest
from astropy import units as u

import hyperseti
from hyperseti.observation.coarse_channel import check_gulp_size
from hyperseti.injection import _wilson, inject_signals, make_background, plot_recovery, recovery_summary

N_TIME = 16


def _zeros(n_chan=1024):
    """Noise-free background with GBT-like metadata."""
    bg = make_background(n_chan=n_chan, noise='gaussian', mean=0.0, std=1.0, seed=0)
    bg.data[:] = 0
    return bg


# ---------------------------------------------------------------- 1: hyperseti.normalize

@pytest.mark.parametrize('order', [
    # Pipeline first (it loads the module that defines normalize), then the package attribute
    'import hyperseti.pipeline, hyperseti; f = hyperseti.normalize',
    # Package attribute first, then the pipeline
    'import hyperseti; f0 = hyperseti.normalize; import hyperseti.pipeline; f = hyperseti.normalize',
])
def test_normalize_attribute_in_fresh_interpreter(order):
    code = (f"{order}\n"
            "import types\n"
            "from hyperseti.processing.preprocess import normalize\n"
            "assert not isinstance(f, types.ModuleType), f\n"
            "assert f is normalize\n")
    subprocess.run([sys.executable, '-c', code], check=True)


def test_public_names_are_not_submodules():
    """A submodule named like a public function would replace it as an attribute once imported."""
    submodules = {m.name for m in pkgutil.iter_modules(hyperseti.__path__)}
    functions = {n for n, (_, attr) in {**hyperseti._LAZY, **hyperseti._GPU_ONLY}.items() if attr is not None}
    assert not submodules & functions


def test_other_package_attributes_unaffected():
    # Submodules not shadowed by a public function stay modules
    importlib.import_module('hyperseti.injection')
    assert isinstance(hyperseti.injection, type(sys))
    hyperseti.some_user_attribute = 1
    assert hyperseti.some_user_attribute == 1
    del hyperseti.some_user_attribute


# ---------------------------------------------------------------- 2: mixed signal keys

def test_inject_signals_mixed_channel_and_f_start():
    bg = _zeros()
    f0 = bg.frequency.start.to('MHz').value
    foff = bg.frequency.step.to('MHz').value
    signals = [{'channel': 100, 'snr': 40.0},
               {'f_start': f0 + 300 * foff, 'snr': 40.0},
               {'f_start': (f0 + 500 * foff) * u.MHz, 'snr': 40.0, 'drift_rate': None}]
    out, tab = inject_signals(bg, signals, noise_std=1.0, return_table=True)
    assert np.allclose(tab['channel'], [100, 300, 500])
    assert np.allclose(tab['drift_rate'], 0.0)
    for ch in (100, 300, 500):
        assert np.allclose(out.data[:, 0, ch], 10.0)


def test_inject_signals_mixed_width():
    bg = _zeros()
    foff_hz = abs(bg.frequency.step.to('Hz').value)
    signals = [{'channel': 100, 'snr': 40.0},
               {'channel': 300, 'snr': 40.0, 'width': 4 * foff_hz},
               {'channel': 500, 'snr': 40.0, 'width_chans': 2.0}]
    _, tab = inject_signals(bg, signals, noise_std=1.0, return_table=True)
    assert np.allclose(tab['width_chans'], [0.0, 4.0, 2.0])
    assert np.allclose(tab['width'], np.array([0.0, 4.0, 2.0]) * foff_hz)


def test_inject_signals_row_without_position_or_snr_raises():
    bg = _zeros()
    with pytest.raises(ValueError, match=r"'f_start' \(MHz\) or 'channel'.*\[1\]"):
        inject_signals(bg, [{'channel': 100, 'snr': 10.0}, {'snr': 10.0}], noise_std=1.0)
    with pytest.raises(ValueError, match=r"'snr'.*\[0\]"):
        inject_signals(bg, [{'channel': 100}, {'channel': 200, 'snr': 10.0}], noise_std=1.0)


# ---------------------------------------------------------------- 3: Wilson / plot_recovery

@pytest.mark.parametrize('z', [1.0, 1.96, 2.0])
def test_wilson_brackets_p_at_extremes(z):
    n = np.arange(1, 200, dtype='float64')
    for k in (np.zeros_like(n), n):
        lo, hi = _wilson(k, n, z)
        p = k / n
        assert np.all(lo <= p) and np.all(p <= hi)
        assert np.all(lo >= 0) and np.all(hi <= 1)


def test_plot_recovery_zero_and_full_completeness():
    # n = 49 at z = 1 gives hi = 1 - 1e-16 for k = n before the fix ('yerr' negative)
    n = 49
    df = pd.DataFrame({
        'snr': [5] * n + [50] * n,
        'recovered': [False] * n + [True] * n,
        'snr_ratio': [np.nan] * n + [1.0] * n,
        'drift_err': [np.nan] * n + [0.0] * n,
        'f_mid_err_hz': [np.nan] * n + [0.0] * n,
    })
    s = recovery_summary(df, by='snr')
    assert s.loc[5, 'completeness_lo'] == 0.0
    assert s.loc[50, 'completeness_hi'] == 1.0
    fig, ax = plot_recovery(df, x='snr')
    assert len(ax.lines) >= 1


# ---------------------------------------------------------------- 4: gulp_size message

@pytest.fixture
def cc_debug(monkeypatch):
    """Let the coarse_channel logger emit debug records for the duration of a test."""
    from hyperseti.observation import coarse_channel
    monkeypatch.setattr(coarse_channel.logger, 'level', logbook.DEBUG)


def _gulp_records(**kwargs):
    with logbook.TestHandler(level=logbook.DEBUG) as handler:
        check_gulp_size(1048576, 262144, 2 * 1048576, n_overlap=1088, **kwargs)
    return [r for r in handler.records if 'does not divide' in r.message]


def test_check_gulp_size_auto_overlap_is_debug(cc_debug):
    recs = _gulp_records(overlap_is_auto=True)
    assert len(recs) == 1 and recs[0].level == logbook.DEBUG


def test_check_gulp_size_explicit_overlap_warns(cc_debug):
    recs = _gulp_records()
    assert len(recs) == 1 and recs[0].level == logbook.WARNING
