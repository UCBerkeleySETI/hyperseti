from __future__ import annotations
import numpy as np
import os
from typing import Any, Callable
from astropy.coordinates import SkyCoord
from astropy.units import Quantity
import itertools
from copy import deepcopy

# Dask SVG HTML plotting
from .thirdparty.svg import svg

# hyperseti
from .dimension_scale import DimensionScale, TimeScale, ArrayBasedDimensionScale
from .gpu import is_cupy_array, to_numpy, as_gpu, cp

# Logging
from .log import get_logger
logger = get_logger('hyperseti.data_array')


class DataArray(object):
    """ An N-dimensional array with dimension scales and metadata

    Designed for large out-of-memory data to read via iterative chunks.
    Provides an sel() 
    
    Provides two main methods:
       * sel() - method to read slices into memory, and compute
         corresponding dimension scale values. Returns a new DataArray
       * iterate_through_data() - method to easily iterate through chunks
         of data. This is a generator which yields DataArrays
    
    End users of hyperseti should use from_fil() or from_h5() and should
    not call this directly.
    
    Constructor must have:
        data: np.array like (e.g. h5py dataset, np.memmap dataset, cp.array)
        dims: tuple of dimension labels, e.g. (time, frequency)
        scales: dict of {dim: DimensionScale}
        attrs: dict of metadata attributes (can be anything)
    """
    def __init__(self, data: np.ndarray, dims: tuple, scales: dict, attrs: dict, units: str=None, 
                 slice_info: tuple=None, parent_shape: tuple=None):
        
        # Check correct setup
        assert isinstance(attrs, dict)
        assert len(data.shape) == len(dims)
        assert isinstance(scales, dict)
        for key in scales.keys():
            try:
                assert key in dims
            except:
                raise ValueError(f"Key {key} not in {dims}")
                
        self.attrs  = attrs
        self.data   = data
        self.dims   = dims
        self.scales = scales
        self.units  = units

        self._filename = None       # Filenames may optionally be added as a hidden value
        
        for dim in dims:
            self.__dict__[dim] = self.scales[dim]
        
        self.slice_info   = slice_info
        self.parent_shape = parent_shape
        self._is_slice = False if slice_info is None else True
    
    @property
    def shape(self) -> tuple:
        """ Return data shape """
        return self.data.shape

    @property
    def space(self) -> str:
        """ Return data memory space (GPU or CPU) """
        if is_cupy_array(self.data):
            return 'gpu'
        else:
            return 'cpu'
    
    @property
    def dtype(self):
        """ Return dtype"""
        return self.data.dtype
    
    @property
    def metadata(self) -> dict:
        """ Split off metadata and return array + dict
        
        Args:
            data_array (DataArray): Data array to split
        
        Returns:
            data, metadata (array + dict)
        """
        metadata = deepcopy(self.attrs)
        metadata["dims"] = self.dims

        for scale_name, scale in self.scales.items():
            if not isinstance(scale, ArrayBasedDimensionScale):       
                metadata[f"{scale_name}_step"] = scale.val_step
                metadata[f"{scale_name}_start"] = scale.val_start
            
                if scale.units is not None:
                    metadata[f"{scale_name}_step"] *= scale.units
                    metadata[f"{scale_name}_start"] *= scale.units
            else:
                metadata[scale_name] = scale.data
        
        if self.slice_info is not None:
            metadata['slice_info'] = self.slice_info

        return metadata
        
    def __repr__(self) -> str:
        r = f"<DataArray: shape={self.shape}, dims={self.dims}>"
        return r
    
    def _repr_html_(self) -> str:
        
        chunks = [(s,) for s in self.data.shape]
        arr_img = svg(chunks)
        
        table = [
            "<table>",
            "  <thead>",
            "    <tr><td> </td><th> Array </th></tr>",
            "  </thead>",
            "  <tbody>",
            f"    <tr><th> Shape </th><td> {self.data.shape} </td> </tr>",
            f"    <tr><th> Dimensions </th><td> {self.dims} </td> </tr>"
            f"    <tr><th> Space </th><td> {self.space} </td> </tr>"
        ]
        

                     
        if self._is_slice:
            table.append(f"    <tr><th> Slice info </th><td> {self.slice_info} </td> </tr>")  
        table.append(f"    <tr><th> Data units </th><td> {self.units} </td> </tr>")
        container_str = str(type(self.data)).split("'")[1]
        table.append(f"    <tr><th> Array type </th><td> {container_str, self.data.dtype} </td> </tr>")
        
        table += ["  </tbody>", "</table>"]
        
        attrs_table = ["<table>", 
                       "<thead><tr><th></th><th>Attributes</th></tr></thead>",
                      "<tbody>"]
        for k, v in self.attrs.items():
            attrs_table.append(f"<tr><th>{k}</th> <td>{str(v).strip('<>')}</td> </tr>")
        attrs_table.append("</tbody></table>")
        
        dims_table = ["<table>", "<thead><tr> <td></td><th>Dimension Scales (start, step) </th></tr></thead>"]
        for k, v in self.scales.items():
            v_units = '' if v.units is None else v.units
            if not isinstance(v, ArrayBasedDimensionScale): 
                dims_table.append(f"<tr><th>{k}</th> <td>{v.val_start, v.val_step} {v_units}</td> </tr>")
            else:
                 dims_table.append(f"<tr><th>{k}</th> <td>{v.data[0], 'non-uniform'} {v_units}</td> </tr>")
        dims_table.append("</tbody></table>")
        
        table = "\n".join(table)
        
        html = [
            "<table>",
            "<tr>",
            "<td>",
            table,
            *attrs_table,
            *dims_table,
            "</td>",
            "<td>",
            arr_img,
            "</td>",
            "</tr>",
            "</table>",
        ]
        return "\n".join(html)
    
    def __array__(self, dtype=None, copy=None):
        """ Returns an evaluated numpy array when np.asarray called. 
        
        See https://numpy.org/neps/nep-0030-duck-array-protocol.html
        """
        if is_cupy_array(self.data):
            arr = to_numpy(self.data)
        elif isinstance(self.data, np.ndarray):
            arr = self.data
        else:
            arr = self.data[:]
        if dtype is not None:
            arr = np.asarray(arr, dtype=dtype)
        if copy:
            arr = np.array(arr, copy=True)
        return arr

    def __duckarray__(self):
        """ Returns itself (original object) 
        
        Note: proposed in NEP 30 but not yet implemented/supported.
        Idea is to return this when np.duckarray is called.
        See https://numpy.org/neps/nep-0030-duck-array-protocol.html
        """
        return self.data    
    
    def sel(self, sel: dict, space: str=None) -> DataArray:
        """ Select subset of data using slices along specified dimension.
        
        Args:
            sel (dict): Dictionary of {dim: slice(start, stop, stride)}.
        
        Example usage:
            # Select every second sample along freq axis, from 0-1000
            ds.sel({'frequency': slice(0, 1000, 2)})   
            # select first 4096 freq channels for first 10 timesteps
            d_h5.sel({'frequency': slice(0, 4096), 'time': slice(0, 10)})
            
        """
        slices = []
        new_scales = {}
        for idx, dim_id in enumerate(self.dims):
            sl = sel.get(dim_id, slice(None))
            slices.append(sl)
            new_scales[dim_id] = self.scales[dim_id][sl]
        slices = tuple(slices)
        data = self.data[slices]
        logger.debug(f"sel data shape: {data.shape}")
        if space == 'cpu':
            data = to_numpy(data)
        elif space == 'gpu':
            data = as_gpu(data)
        else:
            pass

        if self.slice_info is not None:
            composed = []
            for p_sl, c_sl, p_len in zip(self.slice_info, slices, self.parent_shape):
                p_start, p_stop, p_step = p_sl.indices(p_len)
                c_len = len(range(p_start, p_stop, p_step))
                c_start, c_stop, c_step = c_sl.indices(c_len)
                new_start = p_start + c_start * p_step
                new_step = p_step * c_step
                new_n = len(range(c_start, c_stop, c_step))
                new_stop = new_start + new_n * new_step
                composed.append(
                    slice(new_start, None if new_stop < 0 else new_stop,
                          None if new_step == 1 else new_step)
                )
            out_slice_info = tuple(composed)
            out_parent_shape = self.parent_shape
        else:
            out_slice_info = slices
            out_parent_shape = self.data.shape

        out = DataArray(data, self.dims, new_scales, self.attrs.copy(), units=self.units,
                        slice_info=out_slice_info, parent_shape=out_parent_shape)
        out._filename = self._filename
        return out

    def sel_freq(self, f_lo_mhz: float, f_hi_mhz: float, space: str = None) -> DataArray:
        """Select a frequency sub-band in MHz (handles ascending or descending ``foff``).

        Args:
            f_lo_mhz (float): One frequency boundary in MHz.
            f_hi_mhz (float): Other frequency boundary in MHz.
            space (str, optional): Target array space (``'cpu'`` or ``'gpu'``).

        Returns:
            DataArray: Sliced DataArray covering ``[min(f_lo_mhz, f_hi_mhz), max(f_lo_mhz, f_hi_mhz)]``.
        """
        if 'frequency' not in self.dims:
            raise ValueError("DataArray has no 'frequency' dimension")
        f_scale = self.frequency
        f_start = float(f_scale.start.to('MHz').value)
        f_step = float(f_scale.step.to('MHz').value)
        n_chan = self.shape[self.dims.index('frequency')]
        if n_chan == 0:
            raise ValueError("Cannot slice an empty frequency axis")

        f_a, f_b = float(f_lo_mhz), float(f_hi_mhz)
        f_min_req, f_max_req = min(f_a, f_b), max(f_a, f_b)
        f_edge0 = f_start
        f_edge1 = f_start + (n_chan - 1) * f_step
        band_lo, band_hi = min(f_edge0, f_edge1), max(f_edge0, f_edge1)
        if f_max_req < band_lo or f_min_req > band_hi:
            raise ValueError(
                f"Requested frequency range [{f_min_req:.6f}, {f_max_req:.6f}] MHz is outside "
                f"DataArray band [{band_lo:.6f}, {band_hi:.6f}] MHz"
            )

        i0 = int(np.floor((f_a - f_start) / f_step))
        i1 = int(np.ceil((f_b - f_start) / f_step))
        lo = max(0, min(i0, i1))
        hi = min(n_chan, max(i0, i1) + 1)
        if hi <= lo:
            hi = min(n_chan, lo + 1)
        return self.sel({'frequency': slice(lo, hi)}, space=space)
    

    def iterate_through_data(self, dims: tuple, overlap: dict=None, space: str=None):
        """ Generator to iterate through chunks of data
        
        Args:
            dims (dict): Dictionary of {dim: chunk_size}
            overlap (dict): Dictionary of overlap {dim: n_overlap}
            space (str): cpu or gpu memory space 
        
        Example usage:
            # iterate over blocks of frequency and time
            for ds_sub in ds.iterate_through_data({'frequency': 1024, 'time': 10}):
                print(ds_sub.shape)
        
        Notes:
            modified from https://github.com/pangeo-data/xbatcher 
        """
        overlap = {} if overlap is None else overlap

        def _slices(dimsize, size, overlap=0):
            """ return a list of slices to chop up a single dimension """
            if size <= 0:
                raise ValueError(f"Chunk size must be positive, got {size}")
            if overlap < 0 or overlap >= size:
                raise ValueError(f"Overlap must satisfy 0 <= overlap < size ({size}), got {overlap}")
            slices = []
            stride = size - overlap
            for start in range(0, dimsize, stride):
                end = start + size
                if end < dimsize:
                    slices.append(slice(start, end))
                else:
                    slices.append(slice(start, dimsize))
                    break
            return slices
        dim_slices = []
        for dim in dims:
            dim_idx = self.dims.index(dim)
            dimsize = self.data.shape[dim_idx]
            size = dims[dim]
            if size <= 0:
                raise ValueError(f"Chunk size for '{dim}' must be positive, got {size}")
            if size >= dimsize:
                dim_slices.append([slice(0, dimsize, None)]) # Read whole dim
            else:
                olap = overlap.get(dim, 0)
                dim_slices.append(_slices(dimsize, size, olap))
        
        logger.debug(f"dim_slices len({len(dim_slices)}), {dim_slices}")
        
        for slices in itertools.product(*dim_slices):
            selector = {key: slice for key, slice in zip(dims, slices)}
            yield self.sel(selector, space=space)

    def apply_transform(self, transform: Callable[[], Any], *args, **kwargs):
        """ Apply a tranformation function (e.g. np.log) to the data 
        
        Args:
            transform (str or function): Transform function to apply, e.g. 'log', or np.log
                                         If a string is passed, a lookup will be done to find
                                         the corresponding numpy or cupy function.
        """
        func = None
        if callable(transform):
            func = transform
        elif is_cupy_array(self.data):
            func = getattr(cp, transform, None)
        else:
            func = getattr(np, transform, None)
        if func is None:
            raise RuntimeError(f"Could not interpret {transform} as cupy/numpy or callable function")
        self.data = func(self.data, *args, **kwargs)
    
    def split_metadata(self) -> tuple[np.ndarray, dict]:
        """ Split metadata from data
        
        Returns:
            data, metadata (array + dict)
        """
        return split_metadata(self)
    
    def __len__(self):
        return len(self.data)

    def __enter__(self):
        return self

    def close(self):
        try:
            # If file handler exists, call its close function
            self.fh.close()  
        except AttributeError:
            pass
        if isinstance(self.data, np.memmap) and getattr(self.data, '_mmap', None) is not None:
            self.data._mmap.close()

    def __exit__(self, type, value, tb):
        self.close()

def from_metadata(darray: np.ndarray, metadata: dict, dims: tuple=None, units: tuple=None) -> DataArray:
    """ Create a data array from an array + metadata 
    
    Args:
        darray (array-like): Data array (np.array, cp.array, h5py.dataset np.memmap, etc)
        metadata (dict): Metadata dictionary
        dims (list): Names for dimensions of darray
    
    Returns:
        d (DataArray): Data array
    """
    scales = {}
    attrs = deepcopy(metadata)

    if dims is None:
        try:
            dims = attrs.pop("dims")
        except:
            raise RuntimeError("Dimensions must be supplied in metadata or as kwarg")

    for dim_idx, dim in enumerate(dims):
        nstep = darray.shape[dim_idx]
        if dim == 'time':
            time_start, time_step = attrs.pop("time_start"), attrs.pop("time_step")
            # Handle start time as astropy Quantity, or astropy Time
            time_format = 'unix' if isinstance(time_start, Quantity) else time_start.format
            scales[dim] = TimeScale('time', time_start.value, time_step.to('s').value, 
                                nstep, time_format=time_format, time_delta_format='sec')
        else:
            scale_start, scale_step = attrs.pop(f"{dim}_start", 0), attrs.pop(f"{dim}_step", 0)
            logger.debug(f"{dim} {scale_start}")
            scale_unit = None if np.isscalar(scale_start) else scale_start.unit
            scales[dim] = DimensionScale(dim, scale_start, scale_step, 
                                    nstep, units=scale_unit)
        
    
    d = DataArray(darray, dims, scales, attrs, units)
    return d

def split_metadata(data_array: DataArray) -> tuple[np.ndarray, dict]:
    """ Split off metadata and return array + dict
    
    Args:
        data_array (DataArray): Data array to split
    
    Returns:
        data, metadata (array + dict)
    """
    return data_array.data, data_array.metadata


