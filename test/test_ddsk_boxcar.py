"""The spectral kurtosis of hits (``ddsk`` and ``hit_sk``) when boxcar trials are used."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hyperseti.config import resolve_config
from hyperseti.utils.drift import drift_offsets, drift_to_shift
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.injection import inject_signals, make_background

pytestmark = pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")

N_CHAN, N_TIME, N_BEAM = 2**16, 16, 2


@pytest.fixture(scope='module')
def observation():
    """Noise in two beams, with steady and pulsed signals of several widths and drift rates."""
    data = make_background(n_chan=N_CHAN, n_time=N_TIME, n_beam=N_BEAM, seed=5)
    grid = [(w, d) for w in (0, 4, 16, 64) for d in (0.0, 0.1, -0.35, 1.7)]
    signals = pd.DataFrame([
        {'channel': 1500 + 1900 * i, 'drift_rate': d, 'width': w, 'snr': 150.0, 'beam': i % N_BEAM}
        for i, (w, d) in enumerate(grid * 2)])
    noise = np.array(data.data, dtype='float64')
    power = np.array(inject_signals(data, signals).data, dtype='float64')
    # The second half of the band is pulsed: 4 of 16 integrations hold all of the power
    half = 1500 + 1900 * len(grid) - 900
    pulse = np.zeros((N_TIME, 1, 1))
    pulse[5:9] = 4.0
    power[..., half:] = noise[..., half:] + (power - noise)[..., half:] * pulse
    data.data = power.astype('float32')
    return data


def path_sk(data, hit) -> float:
    """Spectral kurtosis of the raw power in the one channel that a hit's drift path is in."""
    dt, df = float(data.time.step.to('s').value), float(data.frequency.step.to('Hz').value)
    n_acc = max(1, round(2 * dt * abs(df)))
    t = np.arange(N_TIME)
    shift = drift_to_shift(np.array([hit.drift_rate]), N_TIME, dt, df)[0]
    y = data.data[t, hit.beam_idx, hit.gulp_channel_idx + drift_offsets(shift, t, N_TIME)].astype('float64')
    return (n_acc * N_TIME + 1) / (N_TIME - 1) * (N_TIME * (y ** 2).sum() / y.sum() ** 2 - 1)


def search(data, kernel: str, **settings) -> pd.DataFrame:
    """Hits of a boxcar and smearing-corrected search, before duplicates are merged."""
    from hyperseti.pipeline import GulpPipeline, create_kernel_managers
    if kernel == 'jetsum':
        pytest.importorskip('jetsum')
    config = resolve_config('standard', kernel=kernel, max_dd=4.0, threshold=15.0, n_boxcar=8,
                            apply_smearing_corr=True, **settings)
    config['hitsearch']['comb_blanking']['enabled'] = False     # it blanks samples of the path
    pipeline = GulpPipeline(data.sel({'frequency': slice(0, N_CHAN)}, space='gpu'), config,
                            kernel_managers=create_kernel_managers())
    pipeline.run()
    return pipeline.peaks


@pytest.mark.parametrize('kernel', ['ddsk', 'jetsum'])
def test_ddsk_is_the_sk_of_the_raw_power_along_the_path(observation, kernel):
    """Whatever the boxcar width, ddsk is the SK in the hit's own channel, for both kernels."""
    hits = search(observation, kernel, n_blank=1)
    assert hits['boxcar_size'].nunique() >= 4 and hits['beam_idx'].nunique() == N_BEAM
    expected = np.array([path_sk(observation, h) for h in hits.itertuples()])
    np.testing.assert_allclose(hits['ddsk'], expected, rtol=0.01, atol=0.005)
    np.testing.assert_allclose(hits['hit_sk'], expected, rtol=0.01, atol=0.005)
    assert expected.min() < 0.1 and expected.max() > 100       # steady and pulsed signals


def test_ddsk_and_hit_sk_agree_with_blanking(observation):
    """Both skip the samples blanked by earlier iterations (the ddsk kernel computes them separately)."""
    # Weaker tones that cross the path of a strong one are found once it has been blanked
    weak = pd.DataFrame([{'channel': 1500 + 1900 * i + 30, 'drift_rate': -1.0, 'width': 4, 'snr': 60.0,
                          'beam': i % N_BEAM} for i in range(8)])
    hits = search(inject_signals(observation, weak), 'ddsk', n_blank=4)
    assert (hits['blank_count'] > 1).any()
    np.testing.assert_allclose(hits['ddsk'], hits['hit_sk'], rtol=0.01, atol=0.005, equal_nan=True)
