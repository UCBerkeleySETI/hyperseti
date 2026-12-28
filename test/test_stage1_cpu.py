"""CPU-only unit tests for Stage 1 fixes and optional CuPy support."""

import io
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import Angle
from astropy.time import Time

from hyperseti.core.data_array import DataArray, from_metadata, split_metadata
from hyperseti.core.dimension_scale import ArrayBasedDimensionScale, DimensionScale, TimeScale
from hyperseti.utils.gpu import HAS_CUPY, require_cupy, to_numpy
from hyperseti.io import from_fil, from_h5, load_config, load_data
from hyperseti.io.hit_writers import write_dat
from hyperseti.utils.log import set_log_level, update_levels
from hyperseti.thirdparty import sigproc
from hyperseti.tsdat import write_header_lines


def _make_h5(path: Path, data: np.ndarray, source_name="TEST", with_coords: bool = True, extra_attrs: dict = None):
    with h5py.File(path, "w") as h5:
        dset = h5.create_dataset("data", data=data)
        dset.attrs["source_name"] = source_name
        dset.attrs["tstart"] = 60000.0
        dset.attrs["tsamp"] = 1.0
        dset.attrs["fch1"] = 1000.0
        dset.attrs["foff"] = -0.001
        if with_coords:
            dset.attrs["src_raj"] = 12.0
            dset.attrs["src_dej"] = -30.0
        for k, v in (extra_attrs or {}).items():
            dset.attrs[k] = v


def _make_fil(path: Path, data: np.ndarray):
    header = {
        "telescope_id": 6,
        "machine_id": 0,
        "data_type": 1,
        "source_name": "TEST_FIL",
        "src_raj": Angle("12h00m00.0s"),
        "src_dej": Angle("-30d00m00.0s"),
        "tstart": 60000.0,
        "tsamp": 1.0,
        "fch1": 1000.0,
        "foff": -0.001,
        "nchans": data.shape[-1],
        "nifs": data.shape[1],
        "nbits": 32,
    }
    with open(path, "wb") as fh:
        fh.write(sigproc.generate_sigproc_header(SimpleNamespace(header=header)))
        fh.write(data.astype("float32").tobytes())


def test_cpu_imports_without_cupy():
    import hyperseti
    import hyperseti.hit_browser
    import hyperseti.io.hit_db
    import hyperseti.plotting
    import hyperseti.utils.timing

    assert hasattr(hyperseti, "__version__")
    arr = np.arange(6, dtype="float32")
    assert np.array_equal(to_numpy(arr), arr)
    if not HAS_CUPY:
        with pytest.raises(ImportError, match="CuPy is required"):
            require_cupy("unit test")
        with pytest.raises(ImportError, match="CuPy is required"):
            _ = hyperseti.find_et


def test_dimension_scale_slicing_indexing_and_math():
    ds = DimensionScale("frequency", 100.0, 0.5, n_step=10, units="MHz")

    # Non-divisible slice step
    sub = ds[1:6:2]
    assert len(sub) == 3
    assert np.allclose(np.asarray(sub), [100.5, 101.5, 102.5])

    # Negative indexing and exact upper bound
    assert np.isclose(ds[-1], 104.5)
    with pytest.raises(IndexError):
        _ = ds[10]
    with pytest.raises(IndexError):
        _ = ds[-11]

    # index() bounds and Quantity val2
    with pytest.raises(ValueError):
        ds.index(105.0)
    with pytest.raises(ValueError):
        ds.index(np.array([100.0, 105.0]))
    i, j = ds.index(101.0 * u.MHz, 105.0 * u.MHz)
    assert (i, j) == (2, 10)

    # Scalar * and / scale both val_start and val_step
    scaled = ds * 2
    assert scaled.val_start == 200.0
    assert scaled.val_step == 1.0
    assert scaled.units == u.MHz

    div_q = ds / (2.0 * u.s)
    assert np.isclose(div_q.val_start, 50.0)
    assert np.isclose(div_q.val_step, 0.25)
    assert div_q.units == (u.MHz / u.s)

    # Scale * scale returns Quantity array
    prod = ds * ds
    assert isinstance(prod, u.Quantity)
    assert np.allclose(prod.to_value(u.MHz ** 2), np.asarray(ds) ** 2)


def test_time_scale_bounds_and_slicing():
    ts = TimeScale("time", 60000.0, 2.0, n_step=5, time_format="mjd", time_delta_format="sec")
    assert ts[-1] == ts[4]
    with pytest.raises(IndexError):
        _ = ts[5]
    sub = ts[0:5:2]
    assert len(sub) == 3


def test_array_based_dimension_scale():
    vals = np.array([0.0, 1.0, 3.0, 7.0])
    s = ArrayBasedDimensionScale("drift_rate", vals, units="Hz/s")
    assert len(s) == 4
    assert s.start == 0.0 * u.Hz / u.s
    assert s[2] == 3.0
    assert isinstance(s[1:3], ArrayBasedDimensionScale)
    assert np.array_equal(np.asarray(s), vals)
    assert np.allclose(s.generate(1, 3).value, [1.0, 3.0])

    s_mhz = s.to("mHz/s")
    assert np.allclose(np.asarray(s_mhz), vals * 1000.0)
    assert s.index(3.0 * u.Hz / u.s) == 2
    assert np.array_equal(s.index(np.array([0.0, 7.0])), [0, 3])
    with pytest.raises(ValueError):
        s.index(10.0)


def test_data_array_chunking_nested_sel_and_metadata(tmp_path):
    raw = np.arange(16 * 2 * 64, dtype="float32").reshape(16, 2, 64)
    md = {
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": 1.0 * u.s,
        "frequency_start": 1000.0 * u.MHz,
        "frequency_step": 1.0 * u.Hz,
        "beam_id_start": 0,
        "beam_id_step": 1,
        "dims": ("time", "beam_id", "frequency"),
    }
    da = from_metadata(raw, md)
    da._filename = "test.h5"

    # Chunk size larger than dimsize should yield whole dim cleanly
    chunks = list(da.iterate_through_data({"frequency": 128, "time": 32}))
    assert len(chunks) == 1
    assert chunks[0].shape == (16, 2, 64)

    # Nested sel preserves _filename, composes slice_info, and does not alias attrs
    s1 = da.sel({"frequency": slice(10, 50)})
    s1.attrs["extra"] = 123
    assert "extra" not in da.attrs
    assert s1._filename == "test.h5"

    s2 = s1.sel({"frequency": slice(5, 25)})
    assert s2.slice_info[2] == slice(15, 35, None)
    assert s2.parent_shape == raw.shape
    assert s2._filename == "test.h5"

    # metadata property includes ArrayBasedDimensionScale
    ab = DataArray(
        np.zeros((3, 1, 4), dtype="float32"),
        ("drift_rate", "beam_id", "frequency"),
        {
            "drift_rate": ArrayBasedDimensionScale("drift_rate", np.array([-1.0, 0.0, 1.0]), "Hz/s"),
            "beam_id": DimensionScale("beam_id", 0, 1, 1),
            "frequency": DimensionScale("frequency", 1000.0, 1.0, 4, "MHz"),
        },
        {"source": "synthetic"},
    )
    md_dr = ab.metadata["drift_rate"]
    assert np.array_equal(md_dr.value, np.array([-1.0, 0.0, 1.0]))
    assert str(md_dr.unit) == "Hz / s"
    _, split_md = split_metadata(ab)
    assert np.array_equal(split_md["drift_rate"].value, np.array([-1.0, 0.0, 1.0]))


def test_io_beam_id_pathlib_and_hdf5_attrs(tmp_path):
    data = np.zeros((4, 2, 16), dtype="float32")
    h5_path = tmp_path / "multi.h5"
    fil_path = tmp_path / "multi.fil"

    _make_h5(h5_path, data, source_name=b"VOYAGER_BYTES", with_coords=False, extra_attrs={"nbeams": 7, "ibeam": 2})
    _make_fil(fil_path, data)

    with load_data(h5_path) as d_h5:
        assert d_h5.attrs["source"] == "VOYAGER_BYTES"
        assert "sky_coord" not in d_h5.attrs
        assert d_h5.attrs["nbeams"] == 7 and d_h5.attrs["ibeam"] == 2
        assert np.array_equal(np.asarray(d_h5.beam_id), [0, 1])
        assert d_h5.beam_id.index(1) == 1

    with load_data(fil_path) as d_fil:
        assert np.array_equal(np.asarray(d_fil.beam_id), [0, 1])
        assert d_fil.beam_id.index(1) == 1


def test_yaml_safe_load_blocks_unsafe_tags(tmp_path):
    import yaml

    bad_yaml = tmp_path / "unsafe.yaml"
    bad_yaml.write_text("x: !!python/object/apply:os.system ['echo hacked']\n")
    with pytest.raises(yaml.YAMLError):
        load_config(str(bad_yaml))


def test_write_dat_quantity_and_tsdat_units(tmp_path):
    data = np.zeros((4, 1, 16), dtype="float32")
    h5_path = tmp_path / "obs.h5"
    _make_h5(h5_path, data)

    hits = pd.DataFrame(
        {
            "drift_rate": [0.5],
            "f_start": [999.995],
            "snr": [25.0],
            "channel_idx": [5],
        }
    )
    dat_path = tmp_path / "obs.dat"
    write_dat(hits, str(dat_path), str(h5_path), max_drift_rate=2.0 * u.Hz / u.s)
    text = dat_path.read_text()
    assert "max_drift_rate:   2.000000" in text

    buf = io.StringIO()
    hdr = {
        "source_name": "TEST",
        "tstart": 60000.0,
        "src_raj": "12:00:00",
        "src_dej": "-30:00:00",
        "tsamp": 1.0,
        "foff": -0.002,
    }
    write_header_lines(buf, str(h5_path), hdr, max_drift_rate=1.0, obs_length=4.0)
    assert "DELTAF(Hz): -2000.000000" in buf.getvalue()


def test_log_no_mutable_default_leak():
    set_log_level("warning")
    update_levels("warning")
