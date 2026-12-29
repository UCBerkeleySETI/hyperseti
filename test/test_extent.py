from hyperseti.processing.hitsearch import get_signal_extents
from hyperseti.utils.extent import get_signal_extent
import cupy as cp

def test_extent():
    d = cp.zeros(shape=(100, 1, 2000))

    N_x = 15
    d[:, 0, 505-N_x:505+N_x] = 100
    d0, p0, g0 = 50, 0, 505
    
    el, eu = get_signal_extent(d, d0, p0, g0)
    assert abs(el + N_x) <= 1
    assert abs(eu - N_x) <= 1

    d0, p0, g0 = 50, 0, 1500
    N_x = 50
    d[:, 0, 1500-N_x:1500+N_x] = 100
    el, eu = get_signal_extent(d, d0, p0, g0)
    assert abs(el + N_x) <= 1
    assert abs(eu - N_x) <= 1


def test_signal_extent_man_boxcar_without_smear():
    """SignalExtentMan.execute with boxcar_size > 1 and n_smear_gpu=None must not read OOB for d0 > 0."""
    import numpy as np
    from hyperseti.kernels.signal_extent import SignalExtentMan

    d = cp.zeros((50, 1, 512), dtype=cp.float32)
    d[37, 0, 200:220] = 20.0
    se = SignalExtentMan()
    el, eu = se.execute(d, np.array([37]), np.array([0]), np.array([210]),
                        threshold=10.0, max_extent=64, n_smear_gpu=None, boxcar_size=4)
    assert int(el[0]) < 0 < int(eu[0])
    assert abs(int(el[0]) + 10) <= 2
    assert abs(int(eu[0]) - 10) <= 2


def test_hitsearch_low_threshold_and_gpu_extents():
    import numpy as np
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.processing.dedoppler import dedoppler
    from hyperseti.processing.hitsearch import hitsearch

    data = np.zeros((16, 1, 512), dtype="float32")
    data[:, 0, 250:255] = 1.0
    da = from_metadata(cp.asarray(data), {
        "frequency_start": 1000.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": 1.0 * u.s,
        "frequency_step": 1.0 * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    })
    da_sliced = da.sel({"frequency": slice(None)})
    dd = dedoppler(da_sliced, max_dd=0.5, plan="optimal")
    hits = hitsearch(dd, threshold=3.0, min_fdistance=32)
    assert len(hits) >= 1
    assert hits["f_start"].iloc[0] > 999.0


if __name__ == "__main__":
    test_extent()