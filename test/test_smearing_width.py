"""Tests of ``dedoppler.smearing_width`` in the pipeline."""
import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.config import resolve_config
from hyperseti.core.data_array import from_metadata
from hyperseti.utils.gpu import HAS_CUPY, cp

N_TIME, N_CHAN = 16, 2**15
TSAMP, FOFF = 18.253611008, -2.7939677238464355


def add_smeared_tone(x, chan, shift, snr):
    """Steady tone whose power in each row is spread evenly over the channels it crosses."""
    tau = (np.arange(200) + 0.5) / 200 - 0.5
    for t in range(N_TIME):
        rows = np.floor(chan + shift / (N_TIME - 1) * (t + tau) + 0.5).astype(int)
        np.add.at(x[t, 0], rows, snr / np.sqrt(N_TIME) / 200)


def to_data_array(x):
    return from_metadata(cp.asarray(x), {
        'dims': ('time', 'beam_id', 'frequency'),
        'time_start': Time(59046.0, format='mjd'), 'time_step': TSAMP * u.s, 'beam_id_start': 0, 'beam_id_step': 1,
        'frequency_start': 8421.0 * u.MHz, 'frequency_step': FOFF * u.Hz,
    })


@pytest.mark.skipif(not HAS_CUPY, reason="needs CuPy")
def test_smearing_width_recovers_fast_tone():
    """A tone crossing nearly two channels per time sample is summed over both of them."""
    from hyperseti.pipeline import GulpPipeline
    x = np.zeros((N_TIME, 1, N_CHAN), dtype='float32')
    add_smeared_tone(x, 9000, 27, 160)                  # 1.8 channels per time sample
    snr = {}
    for width in (None, 'nearest', 'next'):             # None: no smearing correction
        cfg = resolve_config('standard', kernel='ddsk', normalize=False, max_dd=2.0, threshold=10, n_blank=1,
                             apply_smearing_corr=width is not None,
                             set_values={'dedoppler.smearing_width': width or 'next'})      # jetsum does not use it
        snr[width] = GulpPipeline(to_data_array(x), cfg).run()['snr'].max()
    assert min(snr['nearest'], snr['next']) > 1.1 * snr[None]
    assert snr['next'] >= snr['nearest']


def test_smearing_width_options():
    assert resolve_config('standard')['dedoppler']['smearing_width'] == 'next'
    with pytest.raises(ValueError, match='smearing_width'):
        resolve_config('standard', set_values={'dedoppler.smearing_width': 'floor'})
