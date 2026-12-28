from hyperseti.io import from_fil, from_h5
from hyperseti.test_data import voyager_fil, voyager_h5

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.core.data_array import from_metadata, split_metadata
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


if __name__ == "__main__":
    test_context_manager()
    test_load_voyager()
    test_overlap()
    test_data_array_basic()
    test_asarray()
    test_apply_transform()
    test_from_metadata()
