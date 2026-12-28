"""CPU-only compatibility tests for installing and running hyperseti without CuPy."""
import importlib
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

import hyperseti
from hyperseti.convert import load_hit_table
from hyperseti.core.data_array import from_metadata
from hyperseti.utils.filter import apply_boxcar
from hyperseti.findET import cmd_tool as findet_cmd_tool
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.io.hit_db import HitDatabase
from hyperseti.processing.preprocess import normalize
from hyperseti.pipeline import find_et


def test_non_kernel_modules_import_without_cupy():
    modules = [
        "hyperseti",
        "hyperseti.cadence",
        "hyperseti.cadence_cluster",
        "hyperseti.convert",
        "hyperseti.core.data_array",
        "hyperseti.core.dimension_scale",
        "hyperseti.findET",
        "hyperseti.hit_browser",
        "hyperseti.io",
        "hyperseti.io.filterbank",
        "hyperseti.io.hdf5",
        "hyperseti.io.hit_db",
        "hyperseti.io.hit_db_schema",
        "hyperseti.io.hit_writers",
        "hyperseti.io.load_config",
        "hyperseti.io.load_data",
        "hyperseti.io.setigen",
        "hyperseti.observation.barycentric",
        "hyperseti.observation.coarse_channel",
        "hyperseti.observation.telescopes",
        "hyperseti.pipeline",
        "hyperseti.plotting",
        "hyperseti.processing.classification",
        "hyperseti.processing.dedoppler",
        "hyperseti.processing.hitsearch",
        "hyperseti.processing.output",
        "hyperseti.processing.preprocess",
        "hyperseti.processing.preprocess.flagging",
        "hyperseti.processing.preprocess.flagging.iqrm",
        "hyperseti.processing.preprocess.flagging.kurtosis",
        "hyperseti.processing.preprocess.flagging.sumthreshold",
        "hyperseti.processing.screening",
        "hyperseti.singletons",
        "hyperseti.tsdat",
        "hyperseti.utils.drift",
        "hyperseti.utils.extent",
        "hyperseti.utils.filter",
        "hyperseti.utils.gpu",
        "hyperseti.utils.lazy",
        "hyperseti.utils.log",
        "hyperseti.utils.masks",
        "hyperseti.utils.stats",
        "hyperseti.utils.timing",
        "hyperseti.version",
    ]
    for mod in modules:
        imported = importlib.import_module(mod)
        assert imported is not None


def test_apply_boxcar_cpu():
    arr = np.ones((4, 16), dtype="float32")
    out_mean = apply_boxcar(arr.copy(), boxcar_size=4, axis=1, mode="mean")
    out_sum = apply_boxcar(arr.copy(), boxcar_size=4, axis=1, mode="sum")
    out_gauss = apply_boxcar(arr.copy(), boxcar_size=4, axis=1, mode="gaussian")
    assert out_mean.dtype == np.dtype("float32")
    assert np.allclose(out_mean, 1.0)
    assert np.allclose(out_sum[:, 2:-2], 4.0)
    assert float(out_sum[0, 0]) < 4.0 and float(out_sum[0, -1]) < 4.0
    assert np.allclose(out_gauss[:, 2:-2], 2.0)
    assert float(out_gauss[0, 0]) < 2.0 and float(out_gauss[0, -1]) < 2.0


def test_normalize_and_moving_average_cpu():
    rng = np.random.default_rng(123)
    n_t, n_b, n_f = 16, 1, 2048
    x = np.linspace(-1.0, 1.0, n_f, dtype="float64")
    bandpass = (100.0 + 25.0 * x + 15.0 * x**2)[None, None, :]
    noise = (1.0 + 0.1 * rng.normal(0.0, 1.0, size=(n_t, n_b, n_f)))
    raw = (bandpass * noise).astype("float32")

    md = {
        "frequency_start": 1420.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": 18.0 * u.s,
        "frequency_step": 2.79 * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    }

    da_poly = from_metadata(raw.copy(), md)
    normalize(da_poly, poly_fit=2, noise="std")
    pp_poly = da_poly.attrs["preprocess"]
    reconstructed_poly = da_poly.data * pp_poly["scale"][None, :, :] + pp_poly["level"][None, :, :]
    assert np.allclose(reconstructed_poly[:, 0, :], raw[:, 0, :], rtol=1e-4, atol=1e-3)
    assert np.isclose(np.std(da_poly.data), 1.0, atol=0.1)

    da_ma = from_metadata(raw.copy(), md)
    da_ma.data[:, 0, 1000] += 500.0  # narrowband outlier should not corrupt MAD/MA
    normalize(da_ma, bandpass="moving_average", bandpass_window=257, noise="mad")
    pp_ma = da_ma.attrs["preprocess"]
    assert da_ma.data[:, 0, 1000].mean() > 25.0
    bg = np.delete(da_ma.data[:, 0, :], [1000], axis=1)
    assert np.isclose(np.std(bg), 1.0, atol=0.1)
    assert "level" in pp_ma and "scale" in pp_ma


def test_findet_version_and_helpful_cupy_error():
    with pytest.raises(SystemExit) as exc_info:
        findet_cmd_tool(["--version"])
    assert exc_info.value.code == 0

    if not HAS_CUPY:
        with pytest.raises(ImportError, match="cuda12"):
            find_et("nonexistent.h5", {})
        with pytest.raises(ImportError, match="cuda12"):
            _ = hyperseti.find_et


def test_convert_closes_hit_db(tmp_path):
    db_path = tmp_path / "hits.hitdb"
    hits = pd.DataFrame({
        "f_start": [1420.1],
        "drift_rate": [0.2],
        "snr": [25.0],
    })
    with HitDatabase(db_path, mode="w") as db:
        db.add_obs("obs0", hits)

    loaded = load_hit_table(str(db_path))
    assert len(loaded) == 1
    assert np.isclose(loaded["snr"].iloc[0], 25.0)
    # File handle must already be closed so reopening in 'w' succeeds cleanly
    with HitDatabase(db_path, mode="w") as db:
        assert db.list_obs() == []
