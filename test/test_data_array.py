from hyperseti.io import from_fil, from_h5
from hyperseti.test_data import voyager_fil, voyager_h5

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.core.data_array import DataArray, from_metadata, split_metadata
from hyperseti.core.dimension_scale import ArrayBasedDimensionScale, DimensionScale
from hyperseti.utils.gpu import HAS_CUPY, cp

def test_load_voyager():
    d = from_fil(voyager_fil)

    print(d)
    print(d.attrs)
    print(d.dims)
    print(d.scales)
    print(d.data.shape)

    d = from_h5(voyager_h5)

    print(d)
    print(d.attrs)
    print(d.dims)
    print(d.scales)
    print(d.data.shape)

def test_data_array_basic():
    d = from_h5(voyager_h5)
    
    # Test slice data
    sel = d.sel({'frequency': slice(8192, 8192+4096)})
    assert sel.shape == (16, 1, 4096)
    
    # Test iterate through chunks
    counter = 0
    for ds_sub in d.iterate_through_data({'frequency': 1048576 // 16, 'time': 16 // 2}):
        counter += 1
        assert ds_sub.shape == (8, 1, 65536)
        
    assert counter == 16 * 2
    
    assert d.shape == (16, 1, 1048576)
    assert str(d.dtype) == 'float32'
    
    # Test __repr__ and html output
    print(d)
    html = d._repr_html_()

def test_overlap():
    d = from_h5(voyager_h5)
    gen = d.iterate_through_data({'frequency': 8000}, overlap={'frequency': 4000})
    g0 = next(gen)
    g1 = next(gen)  
    assert g0.slice_info[2] == slice(0, 8000, None)
    assert g1.slice_info[2] == slice(4000, 12000, None)

def test_asarray():
    d = from_h5(voyager_h5)
    d_np = np.asarray(d)
    assert isinstance(d_np, np.ndarray)
    
    d = from_fil(voyager_fil)
    d_np = np.asarray(d)
    assert isinstance(d_np, np.ndarray)
    
    if HAS_CUPY:
        d.data = cp.array(d.data)
        d_np = np.asarray(d)
        assert isinstance(d_np, np.ndarray)    
    
    # Test applying random numpy ufunc
    d = from_h5(voyager_h5)
    d_log = np.log(d)
    assert isinstance(d_log, np.ndarray)
    
def test_apply_transform():
    d = from_h5(voyager_h5)
    d_copy = np.copy(d.data[:])
    
    d.apply_transform('sqrt')
    assert np.allclose(d, np.sqrt(d_copy))
    d.apply_transform('power', 2)
    assert np.allclose(d, d_copy)
    
    # test function
    def sqrt(x):
        return np.sqrt(x)
    d.apply_transform(sqrt)
    assert np.allclose(d, sqrt(d_copy))
    
    # Test cupy
    if HAS_CUPY:
        d.data = cp.array(d.data)
        d.apply_transform('log2')
        
        def unlog2(x):
            return cp.power(2, x)
        d.apply_transform(unlog2)
    
    with pytest.raises(RuntimeError):
        d.apply_transform('chicken') # This should fail

def test_from_metadata():
    d = np.zeros(shape=(100, 10, 1000))
    dims = ('time', 'pol', 'frequency')
    metadata = {
        'time_step': 0 * u.s,
        'time_start': Time('2020-01-01T00:00:00', format='isot'),
        'frequency_step': 100 * u.Hz,
        'frequency_start': 1000 * u.MHz,
        'pol_step': 1, 
        'pol_start': 0,
        'chicken': 'this_is_chicken'
    }

    darr = from_metadata(d, metadata, dims)
    print(darr)
    print(darr.dims)
    print(darr.time)
    print(darr.frequency)
    print(darr.attrs)
    print(darr.attrs['chicken'])
    with pytest.raises(RuntimeError):
        from_metadata(d, metadata) # Dims needed!

    metadata["dims"] = dims
    darr = from_metadata(d, metadata)

    d0, m0 = split_metadata(darr)
    d0, m0 = darr.split_metadata()

def test_context_manager():
    with from_h5(voyager_h5) as darr:
        print(darr)    

    with from_fil(voyager_fil) as darr:
        print(darr)


def test_data_array_chunking_nested_sel_and_metadata(tmp_path):
    from hyperseti.core.dimension_scale import ArrayBasedDimensionScale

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


def test_data_array_sel_freq(tmp_path):
    import hyperseti
    from ._helpers import _make_synthetic_h5

    # Negative foff (GBT convention)
    h5_neg = tmp_path / "neg.h5"
    _make_synthetic_h5(h5_neg, n_time=8, n_beam=2, n_chan=512, fch1=1420.0, foff=-1e-6)
    with hyperseti.load_data(h5_neg) as ds:
        cut = ds.sel_freq(1419.999900, 1419.999950, space='cpu')
        f_vals = np.asarray(cut.frequency)
        assert cut.shape[2] > 0
        assert f_vals.max() >= 1419.999949 and f_vals.min() <= 1419.999901
        with pytest.raises(ValueError, match="outside DataArray band"):
            ds.sel_freq(1500.0, 1501.0)

    # Positive foff
    h5_pos = tmp_path / "pos.h5"
    _make_synthetic_h5(h5_pos, n_time=8, n_beam=2, n_chan=512, fch1=1420.0, foff=1e-6)
    with hyperseti.load_data(h5_pos) as ds:
        cut = ds.sel_freq(1420.000100, 1420.000150, space='cpu')
        f_vals = np.asarray(cut.frequency)
        assert f_vals.min() <= 1420.000100 and f_vals.max() >= 1420.000150


def test_metadata_round_trip_array_based_scale():
    from hyperseti.core.dimension_scale import ArrayBasedDimensionScale

    drifts = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    n_chan = 32
    scales = {
        'drift_rate': ArrayBasedDimensionScale('drift_rate', drifts, 'Hz/s'),
        'beam_id': DimensionScale('beam_id', 0, 0, 1, units=''),
        'frequency': DimensionScale('frequency', 1420.0, -1e-6, n_chan, units='MHz'),
    }
    darr = DataArray(np.zeros((len(drifts), 1, n_chan), dtype='float32'),
                     ('drift_rate', 'beam_id', 'frequency'), scales, {'n_integration': 16}, 'counts')
    rebuilt = from_metadata(darr.data, darr.metadata)
    assert isinstance(rebuilt.drift_rate, ArrayBasedDimensionScale)
    np.testing.assert_allclose(np.asarray(rebuilt.drift_rate), drifts)
    assert rebuilt.drift_rate.units == u.Hz / u.s
    assert 'drift_rate' not in rebuilt.attrs
    assert rebuilt.attrs['n_integration'] == 16


def test_data_array_metadata_roundtrip_and_sel_freq():
    from hyperseti.core.dimension_scale import TimeScale

    rng = np.random.default_rng(0)
    data = rng.normal(100.0, 5.0, size=(6, 1, 128)).astype('float32')
    scales = {
        'time': TimeScale('time', 60000.0, 10.0, 6, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', 1420.0, -0.001, 128, units='MHz'),
    }
    ds = DataArray(data, ('time', 'beam_id', 'frequency'), scales, {'source': 'TEST'}, units='counts')
    sliced = ds.sel({'frequency': slice(20, 60)})
    rebuilt = from_metadata(sliced.data, sliced.metadata)
    assert rebuilt.units == sliced.units
    assert rebuilt.slice_info == sliced.slice_info
    assert rebuilt.parent_shape == sliced.parent_shape
    assert np.isclose(rebuilt.time.time_start.mjd, sliced.time.time_start.mjd)

    f_lo, f_hi = 1419.90, 1419.95
    s1 = ds.sel_freq(f_lo, f_hi)
    s2 = ds.sel_freq(f_hi, f_lo)
    assert s1.shape == s2.shape
    assert np.array_equal(s1.data, s2.data)


def test_bug05_iterate_through_data_exact_slices_and_gulp_count():
    from hyperseti.observation.coarse_channel import check_gulp_size

    da = from_metadata(np.zeros((4, 1, 1000), dtype='float32'), {
        'frequency_start': 1000.0 * u.MHz,
        'time_start': Time('2025-01-01T00:00:00'),
        'time_step': 18.0 * u.s,
        'frequency_step': 2.79 * u.Hz,
        'dims': ('time', 'beam_id', 'frequency'),
    })
    chunks = list(da.iterate_through_data({'frequency': 600}, overlap={'frequency': 200}, space='cpu'))
    assert [c.slice_info[-1] for c in chunks] == [slice(0, 600), slice(400, 1000)]

    with pytest.raises(ValueError, match="Overlap"):
        list(da.iterate_through_data({'frequency': 400}, overlap={'frequency': 400}, space='cpu'))

    check_gulp_size(1024, 512, 2048, n_overlap=0)


if __name__ == "__main__":
    test_context_manager()
    test_load_voyager()
    test_overlap()
    test_data_array_basic()
    test_asarray()
    test_apply_transform()
    test_from_metadata()
