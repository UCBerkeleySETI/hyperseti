"""Tests for Stage 4: signal processing, normalization, SK, RFI, hits, and pipeline fixes."""

from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.core.data_array import DataArray, from_metadata
from hyperseti.processing.dedoppler import dedoppler_simple
from hyperseti.core.dimension_scale import ArrayBasedDimensionScale, DimensionScale
from hyperseti.utils.gpu import HAS_CUPY, cp
from hyperseti.processing.hitsearch import create_empty_hits_table, get_signal_extents, merge_hits
from hyperseti.utils.stats import n_accumulations
from hyperseti.processing.screening import screen_hits


def _make_array(data: np.ndarray, df: float = 2.79, dt: float = 18.0, on_gpu: bool = False) -> DataArray:
    md = {
        "frequency_start": 1000.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": dt * u.s,
        "frequency_step": df * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    }
    arr = cp.asarray(data, dtype="float32") if on_gpu else np.asarray(data, dtype="float32")
    da = from_metadata(arr, md)
    da.attrs.update({"source": "TEST", "telescope_id": 6})
    return da


def test_screen_hits_empty_dataframe():
    empty = create_empty_hits_table()
    out = screen_hits(empty, "gbt_seticore2", telescope="GBT")
    assert len(out) == 0
    assert "screen_pass" in out.columns and "screen_flags" in out.columns


def test_dedoppler_simple_signed_drift_cpu():
    from hyperseti.utils.drift import drift_offsets, drift_to_shift

    n_t, n_f = 32, 256
    for drift in (0.5, -0.5):
        data = np.zeros((n_t, 1, n_f), dtype="float32")
        shift = int(drift_to_shift(drift, n_t, 1.0, 1.0))
        offsets = drift_offsets(shift, np.arange(n_t), n_t)
        for t in range(n_t):
            data[t, 0, 128 + int(offsets[t])] = 10.0
        da = _make_array(data, df=1.0, dt=1.0, on_gpu=False)
        out = dedoppler_simple(da, drift * u.Hz / u.s)
        peak_sum = np.max(out.data.sum(axis=0))
        assert np.isclose(peak_sum, n_t * 10.0)


def test_n_accumulations_rounds_and_clamps():
    # Sub-Nyquist product < 1 must clamp to 1, never return 0
    da_small = _make_array(np.zeros((4, 1, 16)), df=0.2, dt=1.0)
    assert n_accumulations(da_small) == 1

    # Float precision near exact integer (e.g. Voyager-like 2 * 18.253611 * 2.7939677 ~ 102)
    da_voy = _make_array(np.zeros((4, 1, 16)), df=2.7939677238464355, dt=18.25361108)
    assert n_accumulations(da_voy) == 102


def test_merge_hits_physical_drift_option():
    # Two hits 1 index apart on a stepped plan and 1 channel apart (not identical),
    # but widely separated in physical drift.
    df = pd.DataFrame({
        "snr": [50.0, 40.0],
        "driftrate_idx": [10, 11],
        "drift_rate": [1.0, 3.0],
        "channel_idx": [500, 501],
        "boxcar_size": [1, 1],
        "beam_idx": [0, 0],
    })
    assert len(merge_hits(df, use_physical_drift=False)) == 1
    assert len(merge_hits(df, use_physical_drift=True, delta_dd=0.05)) == 2


def test_merge_hits_track_overlap():
    # Bright narrow carrier at ch 659989, drift -0.367 Hz/s; wide boxcar duplicate
    # starts 410 ch away at -3.99 Hz/s and sweeps over the carrier track by t_end.
    df = pd.DataFrame({
        "snr": [1064.0, 31.6, 18.8],
        "driftrate_idx": [48, 0, 53],
        "drift_rate": [-0.367, -3.99, -0.265],
        "channel_idx": [659989, 659579, 684149],
        "boxcar_size": [2, 256, 128],
        "beam_idx": [0, 0, 0],
    })
    # Without track overlap params, the 410-ch-away ghost survives
    assert len(merge_hits(df, use_physical_drift=True, delta_dd=0.02)) == 3
    # With track overlap enabled, the ghost is merged while the distant sideband stays
    merged = merge_hits(
        df,
        use_physical_drift=True,
        delta_dd=0.02,
        track_duration=292.057776 * 15 / 16,
        f_step_hz=-2.7939677238464355,
    )
    assert list(merged["channel_idx"]) == [659989, 684149]


def test_get_signal_extents_cpu_series_index():
    data = np.zeros((3, 1, 32), dtype="float32")
    data[1, 0, 10:17] = 20.0
    da = DataArray(
        data,
        ("drift_rate", "beam_id", "frequency"),
        {
            "drift_rate": ArrayBasedDimensionScale("drift_rate", np.array([-1.0, 0.0, 1.0]), "Hz/s"),
            "beam_id": DimensionScale("beam_id", 0, 1, 1),
            "frequency": DimensionScale("frequency", 1000.0, 1e-6, 32, "MHz"),
        },
        {},
    )
    # Deliberately non-0..N-1 DataFrame index to verify positional indexing
    hits = pd.DataFrame(
        {"driftrate_idx": [1], "beam_idx": [0], "gulp_channel_idx": [13]},
        index=[42],
    )
    el, eu = get_signal_extents(da, hits, threshold=10.0)
    assert el[0] == -4 and eu[0] == 4


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_sk_flag_multibeam_2d_and_zero_guard():
    from hyperseti.processing.preprocess.flagging.kurtosis import sk_flag, spectral_kurtosis

    rng = np.random.default_rng(1)
    x = (100.0 * (1.0 + rng.normal(0, 1, (16, 2, 512)) / 10.0)).astype("float32")
    # Put a constant tone only in beam 1 at channel 200
    x[:, 1, 200] = 500.0
    da = _make_array(x, on_gpu=True)

    sk = spectral_kurtosis(da)
    assert sk.shape == (2, 512)
    mask = sk_flag(da, n_sigma=5, pad_mask=True)
    assert mask.shape == (2, 512)
    mask_np = cp.asnumpy(mask)
    assert mask_np[1, 199] and mask_np[1, 200] and mask_np[1, 201]
    # Padding must only happen along frequency, never bleed into beam 0
    assert not mask_np[0, 200]


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_normalize_high_order_poly_and_2d_mask():
    from hyperseti.processing.preprocess import normalize

    n_t, n_b, n_f = 16, 2, 65536
    rng = np.random.default_rng(2)
    u_x = np.linspace(-1.0, 1.0, n_f)
    bp0 = 1000.0 + 200.0 * u_x**2 - 150.0 * u_x**5
    bp1 = 800.0 - 100.0 * u_x**3 + 50.0 * u_x**4
    noise = rng.normal(0.0, 1.0, (n_t, n_b, n_f)).astype("float32")
    noise[:, 0] += bp0[None, :]
    noise[:, 1] += bp1[None, :]

    mask2d = cp.zeros((n_b, n_f), dtype=bool)
    mask2d[0, 1000:1010] = True
    da = _make_array(noise, on_gpu=True)
    out = normalize(da, mask=mask2d, poly_fit=5, noise="std")
    assert np.isclose(float(out.data[:, 0, ~cp.asnumpy(mask2d[0])].mean()), 0.0, atol=1e-4)
    assert np.isclose(float(out.data[:, 0, ~cp.asnumpy(mask2d[0])].std()), 1.0, atol=1e-3)
    assert len(out.attrs["preprocess"]["flagged_fraction_per_beam"]) == 2


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_dedoppler_narrow_bounds_plan_and_attrs():
    from hyperseti.processing.dedoppler import apply_boxcar_drift, dedoppler

    da = _make_array(np.ones((16, 1, 256), dtype="float32"), df=1.0, dt=1.0, on_gpu=True)
    da.attrs["preprocess"] = {"level": cp.ones((1, 256), dtype=cp.float32)}

    # Narrow interval with no integer trials inside must raise ValueError
    with pytest.raises(ValueError, match="no drift trials"):
        dedoppler(da, max_dd=0.02, min_dd=0.01)

    with pytest.raises(ValueError, match="Unknown dedoppler plan"):
        dedoppler(da, max_dd=0.5, plan="full")

    dd = dedoppler(da, max_dd=0.5, plan="optimal")
    assert "preprocess" not in dd.attrs
    # apply_boxcar_drift must not raise NameError
    dd = apply_boxcar_drift(dd)
    assert dd.data.shape[2] == 256


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_hitsearch_low_threshold_and_gpu_extents():
    from hyperseti.processing.dedoppler import dedoppler
    from hyperseti.processing.hitsearch import hitsearch

    data = np.zeros((16, 1, 512), dtype="float32")
    data[:, 0, 250:255] = 1.0
    da = _make_array(data, df=1.0, dt=1.0, on_gpu=True)
    da_sliced = da.sel({"frequency": slice(None)})
    dd = dedoppler(da_sliced, max_dd=0.5, plan="optimal")
    # Threshold < 5 previously crashed get_signal_extent with Signal < threshold
    hits = hitsearch(dd, threshold=3.0, min_fdistance=32)
    assert hits is not None and len(hits) >= 1
    assert hits["f_start"].iloc[0] > 999.0


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_block_sk_zero_level_and_find_et_custom_log(tmp_path):
    from hyperseti.pipeline import find_et
    from hyperseti.processing.preprocess import block_sk

    data = np.ones((8, 1, 128), dtype="float32")
    da = _make_array(data, df=1.0, dt=1.0, on_gpu=True)
    da.attrs["preprocess"] = {
        "level": cp.zeros((1, 128), dtype=cp.float32),
        "scale": cp.ones((1, 128), dtype=cp.float32),
    }
    blk = block_sk(da, n_chan_subband=64, n_dilate=0)
    assert np.all(np.isfinite(blk["blk_sk"]))

    # End-to-end find_et on tiny synthetic HDF5 with 0 hits, custom log_output path, and screening
    h5_path = tmp_path / "empty_obs.h5"
    rng = np.random.default_rng(9)
    raw = rng.normal(100.0, 2.0, (8, 1, 256)).astype("float32")
    with h5py.File(h5_path, "w") as h5:
        dset = h5.create_dataset("data", data=raw)
        dset.attrs["source_name"] = "EMPTY"
        dset.attrs["tstart"] = 60000.0
        dset.attrs["tsamp"] = 18.0
        dset.attrs["fch1"] = 1420.0
        dset.attrs["foff"] = -2.79e-6
        dset.attrs["telescope_id"] = 6

    log_path = tmp_path / "custom.log"
    cfg = {
        "preprocess": {
            "preflag": {"enabled": True, "edges": {"n_chan": 4}},
            "normalize": {"enabled": True},
        },
        "dedoppler": {"kernel": "dedoppler", "max_dd": 0.5, "apply_smearing_corr": True},
        "hitsearch": {
            "threshold": 500.0,
            "min_fdistance": 16,
            "boxcar_search": {"enabled": False},
            "iterative_blanking": {"enabled": False},
        },
        "screening": {"enabled": True, "rules": "gbt_seticore2", "drop": False},
    }
    with find_et(str(h5_path), cfg, gulp_size=256, log_output=str(log_path)) as hb:
        assert len(hb) == 0
        assert "screen_pass" in hb.hit_table.columns
        assert "screen_flags" in hb.hit_table.columns
    assert log_path.exists()


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_blank_hits_uses_merged_peaks():
    from hyperseti.pipeline import GulpPipeline

    # Bright narrow tone at ch 512 with a weaker sideband at ch 620 (108 ch away).
    # With min_fdistance=200, iteration 1 hides ch 620 behind ch 512. Wide boxcars
    # (up to 256) also trigger on ch 512 with large extents; blanking must use only
    # the merged hit so ch 620 survives to be found in iteration 2.
    rng = np.random.default_rng(42)
    data = rng.normal(100.0, 1.0, (16, 1, 1024)).astype("float32")
    data[:, 0, 512] += 200.0
    data[:, 0, 620] += 40.0
    da = _make_array(data, df=1.0, dt=1.0, on_gpu=True)
    cfg = {
        "preprocess": {
            "preflag": {"enabled": False},
            "dc_spike": {"enabled": False},
            "flagging": {"enabled": False},
            "normalize": {"enabled": True, "bandpass": {"enabled": False}},
        },
        "dedoppler": {"kernel": "dedoppler", "max_dd": 0.5, "apply_smearing_corr": False},
        "hitsearch": {
            "threshold": 10.0,
            "min_fdistance": 200,
            "boxcar_search": {"enabled": True, "n_trials": 9},
            "iterative_blanking": {"enabled": True, "max_iter": 3, "padding": 4},
            "merge_duplicates": True,
        },
    }
    hits = GulpPipeline(da, cfg).run()
    chans = set(int(c) for c in hits["channel_idx"])
    assert 512 in chans
    assert 620 in chans
