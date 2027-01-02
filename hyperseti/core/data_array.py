from __future__ import annotations
import html
import numpy as np
from typing import Any, Callable, Iterator
from astropy.units import Quantity
import itertools
from copy import deepcopy

# Dask SVG HTML plotting
from ..thirdparty.svg import svg

# hyperseti
from ..utils.gpu import array_module, is_cupy_array, to_numpy, as_gpu
from .dimension_scale import DimensionScale, TimeScale, ArrayBasedDimensionScale

# Logging
from ..utils.log import get_logger
logger = get_logger('hyperseti.data_array')


class DataArray(object):
    """ An N-dimensional array with dimension scales and metadata

    Designed for large out-of-memory data to read via iterative chunks.
    Provides ``sel()``, ``sel_freq()``, and ``iterate_through_data()``.
    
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
    def __init__(self, data: np.ndarray, dims: tuple, scales: dict, attrs: dict, units: str | None=None, 
                 slice_info: tuple | None=None, parent_shape: tuple | None=None):
        """ Create a DataArray.

        Each dimension's scale is also set as an attribute, e.g. ``d.frequency``.

        Args:
            data (np.ndarray): array-like data (np.ndarray, np.memmap, h5py.Dataset or
                cupy.ndarray), with one axis per entry in dims.
            dims (tuple): dimension labels, e.g. ('time', 'beam_id', 'frequency').
            scales (dict): {dim: DimensionScale}, one per dimension.
            attrs (dict): metadata attributes (can be anything).
            units (str or None): units of the data values, e.g. 'counts'.
            slice_info (tuple or None): for a slice of a larger array, one slice per
                dimension giving its position in the parent array (None if not a slice).
            parent_shape (tuple or None): shape of the parent array this was sliced from.

        Raises:
            TypeError: if ``attrs`` or ``scales`` is not a dict.
            ValueError: if ``len(data.shape) != len(dims)``, a key in ``scales`` is not
                in ``dims``, or a dimension in ``dims`` is missing from ``scales``.
        """
        if not isinstance(attrs, dict):
            raise TypeError(f"attrs must be a dict, got {type(attrs).__name__}")
        if not isinstance(scales, dict):
            raise TypeError(f"scales must be a dict, got {type(scales).__name__}")
        if len(data.shape) != len(dims):
            raise ValueError(
                f"data.ndim ({len(data.shape)}) does not match len(dims) ({len(dims)})"
            )
        for key in scales:
            if key not in dims:
                raise ValueError(f"Key {key} not in {dims}")
        for dim in dims:
            if dim not in scales:
                raise ValueError(f"Dimension '{dim}' missing from scales")
                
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
    def dtype(self) -> np.dtype:
        """ Return dtype"""
        return self.data.dtype
    
    @property
    def metadata(self) -> dict:
        """ Return metadata as a dict, from which from_metadata() can rebuild the DataArray

        A copy of attrs, plus 'dims', '<dim>_start' and '<dim>_step' (Quantities if the
        scale has units) for each evenly spaced scale, the values for each
        ArrayBasedDimensionScale under the dimension name (a Quantity if it has units),
        and 'slice_info' if this is a slice.
        """
        metadata = deepcopy(self.attrs)
        metadata["dims"] = self.dims

        for scale_name, scale in self.scales.items():
            if isinstance(scale, TimeScale):
                metadata[f"{scale_name}_step"] = scale.step
                metadata[f"{scale_name}_start"] = scale.time_start
            elif not isinstance(scale, ArrayBasedDimensionScale):
                metadata[f"{scale_name}_step"] = scale.val_step
                metadata[f"{scale_name}_start"] = scale.val_start

                if scale.units is not None:
                    metadata[f"{scale_name}_step"] *= scale.units
                    metadata[f"{scale_name}_start"] *= scale.units
            else:
                # Unevenly spaced scale (e.g. the stepped drift-rate plan): keep the values,
                # as a Quantity if it has units, so from_metadata() can rebuild it
                metadata[scale_name] = scale.data * scale.units if scale.units is not None else scale.data

        if self.units is not None:
            metadata['units'] = self.units
        if self.slice_info is not None:
            metadata['slice_info'] = self.slice_info
            if self.parent_shape is not None:
                metadata['parent_shape'] = self.parent_shape

        return metadata
        
    def __repr__(self) -> str:
        r = f"<DataArray: shape={self.shape}, dims={self.dims}>"
        return r
    
    def _repr_html_(self) -> str:
        """ HTML summary table and array diagram for Jupyter """
        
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
            attrs_table.append(f"<tr><th>{html.escape(str(k))}</th> <td>{html.escape(str(v).strip('<>'))}</td> </tr>")
        attrs_table.append("</tbody></table>")
        
        dims_table = [
            "<table>",
            "<thead><tr> <td></td><th>Dimension Scales (start, step) </th></tr></thead>",
            "<tbody>",
        ]
        for k, v in self.scales.items():
            v_units = '' if v.units is None else v.units
            if not isinstance(v, ArrayBasedDimensionScale): 
                dims_table.append(f"<tr><th>{html.escape(str(k))}</th> <td>{v.val_start, v.val_step} {v_units}</td> </tr>")
            else:
                start_val = v.data[0] if len(v.data) > 0 else 'empty'
                dims_table.append(f"<tr><th>{html.escape(str(k))}</th> <td>{start_val, 'non-uniform'} {v_units}</td> </tr>")
        dims_table.append("</tbody></table>")
        
        table = "\n".join(table)
        
        html_parts = [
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
        return "\n".join(html_parts)
    
    def __array__(self, dtype=None, copy=None) -> np.ndarray:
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

    def _resolve_sel(self, sel: dict) -> tuple[tuple, dict, tuple, tuple]:
        """Resolve a dimension selection dict to index slices, sliced scales, and parent slice info."""
        unknown = set(sel) - set(self.dims)
        if unknown:
            raise KeyError(f"Unknown dimension(s) {sorted(unknown)}; expected subset of {self.dims}")
        slices = []
        new_scales = {}
        for dim_id in self.dims:
            sl = sel.get(dim_id, slice(None))
            slices.append(sl)
            new_scales[dim_id] = self.scales[dim_id][sl]
        slices_t = tuple(slices)

        if self.slice_info is not None:
            parent_shape = self.parent_shape if self.parent_shape is not None else self.data.shape
            composed = []
            for p_sl, c_sl, p_len in zip(self.slice_info, slices_t, parent_shape):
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
            out_parent_shape = parent_shape
        else:
            out_slice_info = slices_t
            out_parent_shape = self.data.shape

        return slices_t, new_scales, out_slice_info, out_parent_shape

    def _wrap_sel(self, data: Any, new_scales: dict,
                  out_slice_info: tuple, out_parent_shape: tuple) -> DataArray:
        """Wrap already-materialised slice data with scales, attrs, and slice tracking."""
        out = DataArray(data, self.dims, new_scales, self.attrs.copy(), units=self.units,
                        slice_info=out_slice_info, parent_shape=out_parent_shape)
        out._filename = self._filename
        return out

    def sel(self, sel: dict, space: str | None=None) -> DataArray:
        """ Select subset of data using slices along specified dimension.
        
        Args:
            sel (dict): Dictionary of {dim: slice(start, stop, stride)}. Dimensions not
                listed are taken whole.
            space (str or None): 'cpu' to return a NumPy array, 'gpu' a CuPy array; None
                keeps whatever indexing the data returns. When ``space='gpu'`` and the
                backing store implements ``read_gpu(slices)`` (e.g. HDF5 bitshuffle+LZ4),
                the slice is read and decoded directly into GPU memory.

        Returns:
            DataArray: the selection, with sliced scales, a copy of attrs, and slice_info /
            parent_shape giving its position in the original (top-level) array.
        
        Example usage::

            # Select every second sample along freq axis, from 0-1000
            ds.sel({'frequency': slice(0, 1000, 2)})   
            # select first 4096 freq channels for first 10 timesteps
            d_h5.sel({'frequency': slice(0, 4096), 'time': slice(0, 10)})
            
        """
        slices, new_scales, out_slice_info, out_parent_shape = self._resolve_sel(sel)
        if space == 'gpu' and hasattr(self.data, 'read_gpu'):
            data = self.data.read_gpu(slices)
        else:
            data = self.data[slices]
            if space == 'cpu':
                data = to_numpy(data)
            elif space == 'gpu':
                data = as_gpu(data)
        logger.debug(f"sel data shape: {data.shape}")
        return self._wrap_sel(data, new_scales, out_slice_info, out_parent_shape)

    def sel_freq(self, f_lo_mhz: float, f_hi_mhz: float, space: str | None = None) -> DataArray:
        """Select a frequency sub-band in MHz (handles ascending or descending ``foff``).

        Args:
            f_lo_mhz (float): One frequency boundary in MHz.
            f_hi_mhz (float): Other frequency boundary in MHz.
            space (str, optional): Target array space (``'cpu'`` or ``'gpu'``).

        Returns:
            DataArray: Sliced DataArray covering ``[min(f_lo_mhz, f_hi_mhz), max(f_lo_mhz, f_hi_mhz)]``.

        Raises:
            ValueError: if there is no frequency axis, it is empty, or the range lies wholly
                outside the band.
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

        idx_a = (f_min_req - f_start) / f_step
        idx_b = (f_max_req - f_start) / f_step
        i0 = int(np.floor(min(idx_a, idx_b)))
        i1 = int(np.ceil(max(idx_a, idx_b)))
        lo = max(0, i0)
        hi = min(n_chan, i1 + 1)
        if hi <= lo:
            hi = min(n_chan, lo + 1)
        return self.sel({'frequency': slice(lo, hi)}, space=space)
    

    def iterate_through_data(self, dims: dict, overlap: dict | None=None,
                             space: str | None=None) -> Iterator[DataArray]:
        """ Generator to iterate through chunks of data
        
        Args:
            dims (dict): Dictionary of {dim: chunk_size}. A chunk size >= the dimension's
                length reads the whole dimension.
            overlap (dict): Dictionary of overlap {dim: n_overlap} (default: no overlap).
            space (str): cpu or gpu memory space (None keeps the data's own type).

        Yields:
            DataArray: each chunk, as returned by sel(). The last chunk along a dimension
            may be shorter.

        Raises:
            ValueError: if a chunk size is not positive, or an overlap is not in
                [0, chunk_size).
        
        Example usage::

            # iterate over blocks of frequency and time
            for ds_sub in ds.iterate_through_data({'frequency': 1024, 'time': 10}):
                print(ds_sub.shape)
        
        Notes:
            modified from https://github.com/pangeo-data/xbatcher 
        """
        overlap = {} if overlap is None else overlap

        def _slices(dimsize, size, overlap=0):
            """ Return a list of slices to chop up a single dimension """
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
            olap = overlap.get(dim, 0)
            if size <= 0:
                raise ValueError(f"Chunk size for '{dim}' must be positive, got {size}")
            if olap < 0 or olap >= size:
                raise ValueError(f"Overlap must satisfy 0 <= overlap < size ({size}), got {olap}")
            if size >= dimsize:
                dim_slices.append([slice(0, dimsize, None)])  # Read whole dim
            else:
                dim_slices.append(_slices(dimsize, size, olap))

        logger.debug(f"dim_slices len({len(dim_slices)}), {dim_slices}")

        for slices in itertools.product(*dim_slices):
            selector = {key: sl for key, sl in zip(dims, slices)}
            yield self.sel(selector, space=space)

    def apply_transform(self, transform: str | Callable[..., Any], *args, **kwargs) -> None:
        """ Apply a tranformation function (e.g. np.log) to the data 

        The data are replaced in place by ``transform(self.data, *args, **kwargs)``.
        
        Args:
            transform (str or function): Transform function to apply, e.g. 'log', or np.log
                                         If a string is passed, a lookup will be done to find
                                         the corresponding numpy or cupy function.
            ``*args``: extra positional arguments passed to transform.
            ``**kwargs``: extra keyword arguments passed to transform.

        Raises:
            RuntimeError: if a string does not name a numpy (or, for CuPy data, cupy) function.
        """
        func = None
        if callable(transform):
            func = transform
        else:
            xp = array_module(self.data)
            func = getattr(xp, transform, None)
        if func is None:
            raise RuntimeError(f"Could not interpret {transform} as cupy/numpy or callable function")
        self.data = func(self.data, *args, **kwargs)
    
    def split_metadata(self) -> tuple[np.ndarray, dict]:
        """ Split metadata from data
        
        Returns:
            (data, metadata): the data array and DataArray.metadata.
        """
        return split_metadata(self)
    
    def __len__(self) -> int:
        return len(self.data)

    def __enter__(self) -> DataArray:
        return self

    def close(self) -> None:
        """ Close the backing HDF5 file and any associated reader resources, if any

        A memory-mapped file is not unmapped here, because arrays returned by sel() may
        still point to it; it is released when the last of them is deleted.
        """
        close_data = getattr(self.data, 'close', None)
        if callable(close_data):
            close_data()
        try:
            # If file handler exists, call its close function
            self.fh.close()
        except AttributeError:
            pass

    def __exit__(self, type, value, tb) -> None:
        self.close()

def from_metadata(darray: np.ndarray, metadata: dict, dims: tuple | None=None,
                  units: str | None=None) -> DataArray:
    """ Create a data array from an array + metadata 

    The time scale is built from 'time_start' (Quantity in s since the unix epoch, or
    astropy Time) and 'time_step' (Quantity). Every other dimension uses '<dim>_start' and
    '<dim>_step' (default 0), with units taken from '<dim>_start' if it is a Quantity,
    except that a 1D array (or Quantity) of length n stored under '<dim>' itself, as
    DataArray.metadata does for an unevenly spaced scale, becomes an
    ArrayBasedDimensionScale. These keys are removed; the rest of metadata becomes attrs.
    
    Args:
        darray (array-like): Data array (np.array, cp.array, h5py.dataset np.memmap, etc)
        metadata (dict): Metadata dictionary (e.g. from DataArray.metadata).
        dims (tuple): Names for dimensions of darray (default: metadata['dims']).
        units (str or None): units of the data values.
    
    Returns:
        DataArray: Data array

    Raises:
        RuntimeError: if dims is not given and metadata has no 'dims' key.
    """
    scales = {}
    attrs = deepcopy(metadata)
    md_units = attrs.pop("units", None)
    if units is None:
        units = md_units
    slice_info = attrs.pop("slice_info", None)
    parent_shape = attrs.pop("parent_shape", None)

    if dims is None:
        try:
            dims = attrs.pop("dims")
        except KeyError:
            raise RuntimeError("Dimensions must be supplied in metadata or as kwarg")

    for dim_idx, dim in enumerate(dims):
        nstep = darray.shape[dim_idx]
        if dim == 'time':
            time_start, time_step = attrs.pop("time_start"), attrs.pop("time_step")
            # Handle start time as astropy Quantity, or astropy Time
            if isinstance(time_start, Quantity):
                time_format = 'unix'
                t0_val = time_start.to('s').value
            else:
                time_format = time_start.format
                t0_val = time_start.value
            scales[dim] = TimeScale('time', t0_val, time_step.to('s').value,
                                    nstep, time_format=time_format, time_delta_format='sec')
        elif dim in attrs and f"{dim}_start" not in attrs and np.ndim(attrs[dim]) == 1 \
                and len(attrs[dim]) == nstep:
            # Values stored by DataArray.metadata for an ArrayBasedDimensionScale
            vals = attrs.pop(dim)
            scale_unit = vals.unit if isinstance(vals, Quantity) else None
            scales[dim] = ArrayBasedDimensionScale(dim, np.asarray(getattr(vals, 'value', vals)),
                                                   units=scale_unit)
        else:
            scale_start, scale_step = attrs.pop(f"{dim}_start", 0), attrs.pop(f"{dim}_step", 0)
            logger.debug(f"{dim} {scale_start}")
            scale_unit = None if np.isscalar(scale_start) else scale_start.unit
            scales[dim] = DimensionScale(dim, scale_start, scale_step, 
                                    nstep, units=scale_unit)

    return DataArray(
        darray, dims, scales, attrs, units=units,
        slice_info=slice_info, parent_shape=parent_shape,
    )

def split_metadata(data_array: DataArray) -> tuple[np.ndarray, dict]:
    """ Split off metadata and return array + dict
    
    Args:
        data_array (DataArray): Data array to split
    
    Returns:
        (data, metadata): the data array and DataArray.metadata.
    """
    return data_array.data, data_array.metadata


