"""Tests for Stage 3: blanking, utils, KernelManager, and CUDA kernel fixes."""

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.processing.preprocess import blank_edges
from hyperseti.processing.hitsearch import blank_hit, blank_hits
from hyperseti.core.data_array import DataArray, from_metadata
from hyperseti.core.dimension_scale import DimensionScale
from hyperseti.utils.gpu import HAS_CUPY, cp
from hyperseti.utils.timing import timeme


def _make_cpu_array(data: np.ndarray, df: float = 1.0, dt: float = 1.0) -> DataArray:
    md = {
        "frequency_start": 1000.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": dt * u.s,
        "frequency_step": df * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    }
    return from_metadata(data, md)


def test_blank_edges_zero_and_positive():
    data = np.ones((4, 1, 16), dtype="float32")
    da = _make_cpu_array(data.copy())
    blank_edges(da, 0)
    assert np.all(da.data == 1.0)

    blank_edges(da, 3)
    assert np.all(da.data[..., :3] == 0.0)
    assert np.all(da.data[..., -3:] == 0.0)
    assert np.all(da.data[..., 3:-3] == 1.0)


def test_blank_hit_cpu_edge_clamping_no_wraparound():
    """Blanking near channel 0 must not wrap around via negative indexing."""
    data = np.ones((8, 2, 32), dtype="float32")
    da = _make_cpu_array(data, df=1.0, dt=1.0)
    # Start at channel 1 (1000 MHz + 1 Hz), drift negatively off the left edge
    blank_hit(da, 1000.0 * u.MHz + 1.0 * u.Hz, -0.5 * u.Hz / u.s, padding=2)
    # The path (shift -4 over 7 steps, as in the GPU kernel) reaches channel -3 at the
    # last step, so the +-2 channel window stops short of channel 0 there
    assert np.all(da.data[:7, :, 0] == 0.0)
    assert np.all(da.data[7, :, 0] == 1.0)
    # High end of the band must remain completely untouched
    assert np.all(da.data[:, :, 16:] == 1.0)


def test_blank_hits_cpu_hz_axis_with_mhz_f_start():
    """blank_hits must convert MHz f_start to the DataArray's frequency units (e.g. Hz)."""
    data = np.ones((8, 1, 64), dtype="float32")
    da = DataArray(
        data,
        ("time", "beam_id", "frequency"),
        {
            "time": DimensionScale("time", 60000.0, 1.0, 8, "s"),
            "beam_id": DimensionScale("beam_id", 0, 1, 1),
            "frequency": DimensionScale("frequency", 6095.214842353016e6, 2.7939677238464355, 64, "Hz"),
        },
        {"source": "SYNTH"},
    )
    assert str(da.frequency.units) == "Hz"
    f_hit_mhz = (da.frequency[20] * da.frequency.units).to(u.MHz).value
    df_hits = pd.DataFrame({
        "f_start": [f_hit_mhz],
        "drift_rate": [0.0],
        "boxcar_size": [1],
    })
    blank_hits(da, df_hits, padding=1)
    assert np.all(da.data[:, 0, 20] == 0.0)
    assert np.all(da.data[:, 0, 40:] == 1.0)


def test_timeme_preserves_metadata_and_return_value():
    @timeme
    def sample_fn(x, y=2):
        """Sample docstring."""
        return x + y

    assert sample_fn.__name__ == "sample_fn"
    assert sample_fn.__doc__ == "Sample docstring."
    assert sample_fn(3, y=4) == 7


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_kernel_manager_info_and_pool_safety():
    from hyperseti.kernels.dedoppler import DedopplerMan

    pool = cp.get_default_memory_pool()
    unrelated = cp.empty(1024 * 1024, dtype=cp.float32)
    del unrelated
    cached_before = pool.total_bytes()
    assert cached_before > 0

    mm = DedopplerMan()
    mm.init(8, 1, 256, 4)
    info = mm.info()
    assert "DedopplerMan workspace" in info
    assert "Grid:" in info and "Block:" in info
    assert "None" not in info
    del mm
    # Deleting KernelManager must not evict all blocks from global memory pool
    assert pool.total_bytes() >= cached_before


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_peak_finder_nms_and_nan_handling():
    from hyperseti.kernels.peak_finder import PeakFinderMan, filter_adjacent_hits

    # 3-hit chain across blocks: f=[7, 8, 16] with val=[25, 20, 30], min_spacing=15.
    # f=7 and f=16 are 9 apart (< 15), so only f=16 (val=30) must survive.
    vals = cp.asarray([25.0, 20.0, 30.0], dtype=cp.float32)
    f_idx = cp.asarray([7, 8, 16], dtype=cp.int32)
    t_idx = cp.asarray([0, 0, 0], dtype=cp.int32)
    hv, hf, ht = filter_adjacent_hits(vals, f_idx, t_idx, min_spacing=15.0)
    assert cp.asnumpy(hf).tolist() == [16]
    assert cp.asnumpy(hv).tolist() == [30.0]

    # Ties: leftmost survives
    hv_tie, hf_tie, _ = filter_adjacent_hits(
        cp.asarray([20.0, 20.0], dtype=cp.float32),
        cp.asarray([10, 15], dtype=cp.int32),
        cp.asarray([0, 0], dtype=cp.int32),
        min_spacing=10.0,
    )
    assert cp.asnumpy(hf_tie).tolist() == [10]

    # NaN at index 0 must not mask valid peaks in maxKernel or maxReduceKernel
    arr = np.zeros((4, 1, 16), dtype="float32")
    arr[0, 0, 2] = np.nan
    arr[2, 0, 2] = 42.0
    arr[0, 0, 8] = np.nan
    arr[1, 0, 10] = 17.0
    pf = PeakFinderMan()
    pf.init(N_chan=16, N_time=4, K=4)
    assert "Grid:" in pf.info() and "None" not in pf.info()
    mv, mf, mt = pf.find_peaks(cp.asarray(arr))
    assert np.isclose(mv[0], 42.0) and mf[0] == 2 and mt[0] == 2
    assert np.isclose(mv[2], 17.0) and mf[2] == 10 and mt[2] == 1


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_smear_corr_uniform_scale_edges_and_large_smear():
    from cupyx.scipy.ndimage import uniform_filter1d
    from hyperseti.kernels.smear_corr import SmearCorrMan, apply_smear_corr

    n_dopp, n_beam, n_chan = 4, 2, 1024
    rng = np.random.default_rng(11)
    raw = rng.normal(0.0, 1.0, (n_dopp, n_beam, n_chan)).astype("float32")

    # Uniform DimensionScale (not ArrayBasedDimensionScale) and odd/even/large smear widths
    dd_scale = DimensionScale("drift_rate", 0.0, 2.0, n_dopp, units="Hz/s")
    da = DataArray(
        cp.asarray(raw),
        ("drift_rate", "beam_id", "frequency"),
        {
            "drift_rate": dd_scale,  # drifts [0, 2, 4, 6] channels per sample for df=1, dt=1
            "beam_id": DimensionScale("beam_id", 0, 1, n_beam),
            "frequency": DimensionScale("frequency", 1000.0, 1.0, n_chan, units="Hz"),
        },
        {"integration_time": 10.0 * u.s, "n_integration": 10},
    )
    sc = SmearCorrMan()
    out = apply_smear_corr(da, mm=sc)
    out_np = cp.asnumpy(out.data)
    for d_idx, width in enumerate([1, 3, 5, 7]):
        if width > 1:
            ref = cp.asnumpy(uniform_filter1d(cp.asarray(raw[d_idx, 0]), size=width) * np.sqrt(width))
            assert np.allclose(out_np[d_idx, 0, 10:-10], ref[10:-10], atol=1e-4)
        else:
            assert np.allclose(out_np[d_idx, 0], raw[d_idx, 0])
    # Re-running on same DataArray with same SmearCorrMan must not race
    out2 = apply_smear_corr(out, mm=sc)
    assert np.isfinite(cp.asnumpy(out2.data)).all()

    # Large N_smear > 256 fallback path
    da_big = DataArray(
        cp.ones((1, 1, 1024), dtype=cp.float32),
        ("drift_rate", "beam_id", "frequency"),
        {
            "drift_rate": DimensionScale("drift_rate", 300.0, 1.0, 1, units="Hz/s"),
            "beam_id": DimensionScale("beam_id", 0, 1, 1),
            "frequency": DimensionScale("frequency", 1000.0, 1.0, 1024, units="Hz"),
        },
        {"integration_time": 10.0 * u.s, "n_integration": 10},
    )
    out_big = apply_smear_corr(da_big)
    assert np.isclose(cp.asnumpy(out_big.data)[0, 0, 512], np.sqrt(301.0), rtol=1e-4)


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_dedoppler_tiling_sk_zero_and_edge_nvalid():
    from hyperseti.kernels.dedoppler import DedopplerMan

    T, B, F = 16, 1, 256
    # Blanked zeros must produce NaN SK, not 0 or Inf
    zeros = np.zeros((T, B, F), dtype="float32")
    da_z = _make_cpu_array(zeros, df=1.0, dt=0.5)
    da_z.data = cp.asarray(da_z.data)
    mm = DedopplerMan()
    mm.init(T, B, F, 5, kernel="ddsk")
    dd, sk = mm.execute(da_z, cp.asarray([-2, -1, 0, 1, 2], dtype=cp.int32))
    assert np.all(cp.asnumpy(dd) == 0.0)
    assert np.all(np.isnan(cp.asnumpy(sk)))

    # Edge-truncated drift paths on constant positive data must use n_valid so SK ~ 0
    ones = np.ones((T, B, F), dtype="float32")
    da_1 = _make_cpu_array(ones, df=1.0, dt=0.5)
    da_1.data = cp.asarray(da_1.data)
    mm.init(T, B, F, 17, kernel="ddsk")
    shifts = np.arange(-8, 9, dtype="int32")
    _, sk1 = mm.execute(da_1, cp.asarray(shifts))
    sk1_np = cp.asnumpy(sk1)
    # Shift +8 over T=16 offsets by round(t/2) channels (half away from zero), so the
    # paths from channels F-5..F-2 leave the band part-way but keep >= 3 valid samples.
    assert np.allclose(sk1_np[16, 0, -5:-1], 0.0, atol=1e-5)
    # From channel F-1 the path is off the band from t=1 (round(0.5) = 1): only the
    # t=0 sample is valid (n_valid = 1), so SK is undefined and must be NaN, not 0 or Inf.
    assert np.isnan(sk1_np[16, 0, -1])


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_blank_hits_gpu_empty_and_edge_padding():
    from hyperseti.processing.hitsearch import blank_hits_gpu
    from hyperseti.kernels.blank_hits import BlankHitsMan

    T, B, F = 8, 1, 64
    da = _make_cpu_array(np.ones((T, B, F), dtype="float32"))
    da.data = cp.asarray(da.data)

    # Empty DataFrame must be a safe no-op
    empty = pd.DataFrame(columns=["gulp_channel_idx", "extent_lower", "extent_upper", "drift_rate", "beam_idx"])
    blank_hits_gpu(da, empty)
    assert np.all(cp.asnumpy(da.data) == 1.0)

    # Center drifts to chan = -round(2 * 7 / 8) = -2 at t=7 (off the band), but the
    # upper padding (+3) must still blank [0, 1] without wrapping to the far edge
    bm = BlankHitsMan()
    bm.init(T, B, F, 1)
    bm.execute(
        da.data,
        cp.asarray([0], dtype=cp.int32),
        cp.asarray([-2], dtype=cp.int32),
        cp.asarray([-2], dtype=cp.int32),
        cp.asarray([3], dtype=cp.int32),
    )
    arr = cp.asnumpy(da.data)[:, 0]
    assert np.all(arr[7, :2] == 0.0)
    assert np.all(arr[7, 2:] == 1.0)
