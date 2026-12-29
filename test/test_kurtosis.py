from hyperseti.io import from_fil, from_h5
from hyperseti.processing.preprocess.flagging.kurtosis import spectral_kurtosis, sk_flag
from hyperseti.test_data import voyager_h5

import cupy as cp
from astropy import units as u
import pylab as plt
import numpy as np
import os

import hyperseti

def test_kurtosis():
    h5 = from_h5(voyager_h5)
    h5.data = cp.asarray(h5.data[:])

    d = spectral_kurtosis(h5)
    print("after spectral_kurtosis, d.shape: {}, d: {}".format(d.shape, d))
    
    m = sk_flag(h5, n_sigma_upper=3, n_sigma_lower=2, flag_upper=True, flag_lower=True)
    print("Mask after sk_flag:", m)
    m = sk_flag(h5, n_sigma_upper=3, n_sigma_lower=2, flag_upper=False, flag_lower=True)
    print("Mask after sk_flag:", m)
    m = sk_flag(h5, n_sigma_upper=3, n_sigma_lower=2, flag_upper=True, flag_lower=False)
    print("Mask after sk_flag:", m)


def test_sk_flag_multibeam_2d_and_zero_guard():
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata

    rng = np.random.default_rng(1)
    x = (100.0 * (1.0 + rng.normal(0, 1, (16, 2, 512)) / 10.0)).astype("float32")
    x[:, 1, 200] = 500.0
    da = from_metadata(cp.asarray(x), {
        "frequency_start": 1000.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": 18.0 * u.s,
        "frequency_step": 2.79 * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    })

    sk = spectral_kurtosis(da)
    assert sk.shape == (2, 512)
    mask = sk_flag(da, n_sigma=5, pad_mask=True)
    assert mask.shape == (2, 512)
    mask_np = cp.asnumpy(mask)
    assert mask_np[1, 199] and mask_np[1, 200] and mask_np[1, 201]
    assert not mask_np[0, 200]

if __name__ == "__main__":
    test_kurtosis()
