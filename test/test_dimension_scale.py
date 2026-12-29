from hyperseti.core.dimension_scale import DimensionScale, TimeScale
import numpy as np
from astropy import units as u
import pytest

def test_dimension_scale():
    print("\n-------TESTING DimensionScale-------")
    ds = DimensionScale('frequency', 1000, 0.1, n_step=100, units=u.GHz)
    print(ds)
    ds = DimensionScale('frequency', 1000, 0.1, n_step=100, units='GHz')
    print(ds)

    print("SHAPE", ds.shape)
    print("LEN", len(ds))
    print("NDIM", ds.ndim)

    # Check conversion to array
    print(np.asarray(ds))
    # print(np.duckarray(ds)) NOT YET IMPLEMENTED
    ds_arr = ds.generate(0, 10)
    print(ds_arr)


    # Check fancy indexing
    print("--INDEXING---")
    print(ds[10:20])
    print(ds[10:20:2])
    print(np.asarray(ds[10:20:2]))
    print(ds_arr[5:9])
    print(ds[6])

    # Check reverse indexing
    print(ds.index(1008))
    print(ds.index(1008, 1010))
    print(ds.index(np.arange(1000, 1010)))

    # Check addition / sub /mult /div
    ds1 = DimensionScale('frequency', 1000, 0.1, n_step=100, units='MHz')
    ds2 = DimensionScale('frequency', 1, 0.001, n_step=100, units='GHz')
    ds3 = DimensionScale('frequency', 2, 0.001, n_step=100, units='GHz')
    
    ds_new = ds1 + ds2
    try:
        ds1 +  DimensionScale('raise_error', 1, 1, n_step=1001, units='GHz')
    except ValueError:
        print("Caught non-matching lengths error")

    try:
        ds1 + DimensionScale('raise_error', 1, 1, n_step=100, units='Jy')
    except ValueError:
        print("Caught incompatible unit addition error")

    print (ds_new)
    assert ds_new.val_start == 2000.0
    assert ds_new.units == u.MHz

    ds_new = ds3 - ds2
    print(ds_new)
    assert ds_new.val_start == 1.0
    assert ds_new.units == u.GHz

    ds_new = ds2 * ds3
    print(ds_new)
    ds_new = ds2 / ds3
    print(ds_new)

    # Check unit conversion
    ds_new = ds1.to('Hz')
    print(ds_new)

def test_scalar_add():
    print("\n-------TESTING DimensisonScale Arithmetic-------")
    ds1 = DimensionScale('frequency', 1000, 0.1, n_step=100, units='MHz')
    print(ds1)
    print(ds1 + 9)
    print(ds1 + (9*u.MHz))
    print(ds1 + (9000*u.kHz))

    print(ds1 - 9)
    print(ds1 - (9*u.MHz))
    print(ds1 - (9000*u.kHz))
    
    print(ds1 * 9)
    print(ds1 * (9*u.MHz))
    print(ds1 * (9000*u.kHz))

    print(ds1 / 9)
    print(ds1 / (9*u.MHz))
    print(ds1 / (9000*u.kHz))
    
def test_time_scale():
    print("\n-------TESTING TimeScale-------")
    # Values from Voyager test data in blimpy/turboseti repo
    tstart = 57650.78209490741  # MJD
    tsamp  = 18.253611008       # Seconds
    
    ts = TimeScale('time', tstart, tsamp, 16, time_format='mjd', time_delta_format='sec')
    print(ts)
    print(np.asarray(ts))
    print(ts.generate())
    print(ts[0:8:2])
    print(ts[0:8:2].generate())
    print(ts[0])
    
    # Subtracting times will give a DimensionScale
    # Although this isn't something that makes much sense to do in reality
    ts1 = TimeScale('time', tstart, tsamp, 16, time_format='mjd', time_delta_format='sec')
    ts2 = TimeScale('time', tstart + 1, tsamp, 16, time_format='mjd', time_delta_format='sec')
    print(ts2 - ts1)


def test_raises():
    print("\n-------TESTING Error Raising-------")
    ds = DimensionScale('frequency', 1000, 0.1, n_step=100, units='MHz')
    ts = TimeScale('time', 60000, 1.0, 16, time_format='mjd', time_delta_format='sec')

    with pytest.raises(IndexError):
        ds[100000]
    
    with pytest.raises(IndexError):
        ts[100000]
    
    with pytest.raises(TypeError): 
        # TypeError: no implementation found for 'numpy.mean' on types that
        # implement __array_function__: [<class 'hyperseti.dimension_scale.DimensionScale'>]
        np.mean(ds)
    
    with pytest.raises(ValueError):
        ds.index(-1)
    
    with pytest.raises(ValueError):
        ds.index(np.arange(-1, 1, 0.1))

    with pytest.raises(ValueError):
        ds.index(1001, -9)
    
    with pytest.raises(TypeError):
        np.concatenate((ds, ds))
    

  
def test_index():
    # Test index() method works with quantities
    ds1 = DimensionScale('frequency', 1000, 0.1, n_step=100, units='MHz')
    q = 1001 * u.MHz

    print(ds1.index(q))
    q = np.array([1000, 1001, 1002.11]) * 1e6 * u.Hz
    print(ds1.index(q))
    assert np.allclose(ds1.index(q), [0, 10, 21])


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
    from hyperseti.core.dimension_scale import ArrayBasedDimensionScale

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


def test_dimension_scale_unit_adoption_and_guards():
    from hyperseti.core.dimension_scale import ArrayBasedDimensionScale

    scale = DimensionScale('freq', 100.0 * u.MHz, -0.001 * u.MHz, 16, units=None)
    assert scale.units == u.MHz

    zero_step = DimensionScale('bad', 0.0, 0.0, 8, units='Hz')
    with pytest.raises(ValueError):
        zero_step.index(0.0)

    empty_arr = ArrayBasedDimensionScale('empty', np.array([], dtype='float64'), 'Hz')
    assert len(empty_arr) == 0
    with pytest.raises(ValueError):
        _ = empty_arr.start


if __name__ == "__main__":
    test_dimension_scale()
    test_time_scale()
    test_scalar_add()
    test_raises()
    test_index()
