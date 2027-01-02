"""Read filterbank-style HDF5 files into a DataArray."""
from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Any

import h5py
import hdf5plugin  # noqa: F401  (registers bitshuffle/LZ4 filter for h5py CPU reads)
import numpy as np

from ..core.data_array import DataArray
from ..utils.gpu import HAS_CUPY, PinnedHostBuffer, as_gpu, cp, require_cupy
from ._header import data_array_from_header
from .bitshuffle import BitshuffleReader, CompressedSlice

if TYPE_CHECKING:
    from ..kernels.bitshuffle import BitshuffleDecodeMan


class HDF5DatasetProxy:
    """Thin ``h5py.Dataset`` wrapper that accelerates ``space='gpu'`` slices.

    CPU indexing (``proxy[slices]``, ``np.asarray(proxy)``) passes straight through to
    the underlying ``h5py.Dataset`` with its HDF5 chunk cache untouched. When
    ``DataArray.sel(..., space='gpu')`` (or the pipeline prefetcher) reads a slice on a
    CUDA system, eligible bitshuffle+LZ4 float32 datasets are read directly from disk
    and decoded on the GPU via ``BitshuffleDecodeMan``.
    """

    def __init__(self, dataset: h5py.Dataset, filename: str, gpu_decompress: bool | str = 'auto') -> None:
        self._dataset = dataset
        self._filename = filename
        self._gpu_decompress = gpu_decompress
        self._lock = threading.Lock()
        self._reader: BitshuffleReader | None = None
        self._reader_checked: bool = False
        self._decoders: dict[int, BitshuffleDecodeMan] = {}
        self._staging_buf: PinnedHostBuffer | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self._dataset.shape

    @property
    def dtype(self) -> np.dtype:
        return self._dataset.dtype

    @property
    def ndim(self) -> int:
        return self._dataset.ndim

    @property
    def size(self) -> int:
        return self._dataset.size

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, key: Any) -> Any:
        return self._dataset[key]

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        arr = self._dataset[:]
        if dtype is not None:
            arr = np.asarray(arr, dtype=dtype)
        if copy:
            arr = np.array(arr, copy=True)
        return arr

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)

    def __repr__(self) -> str:
        return f"<HDF5DatasetProxy shape={self.shape} dtype={self.dtype}>"

    def _get_reader(self) -> BitshuffleReader | None:
        """Lazily inspect the dataset on the first GPU read."""
        if not self._gpu_decompress or not HAS_CUPY:
            return None
        if not self._reader_checked:
            with self._lock:
                if not self._reader_checked:
                    reader = BitshuffleReader(self._dataset, self._filename)
                    self._reader = reader if reader.eligible else None
                    self._reader_checked = True
        return self._reader

    @property
    def can_gpu_read(self) -> bool:
        """True if direct GPU bitshuffle+LZ4 decoding is available for this dataset."""
        return self._get_reader() is not None

    def stage_gpu(self, slices: tuple[Any, ...], *, buf: PinnedHostBuffer | None = None) -> CompressedSlice | None:
        """Read raw compressed bytes for ``slices`` into host memory (thread-safe, CPU-only).

        Args:
            slices (tuple): 3-tuple of slices along ``(time, beam_id, frequency)``.
            buf (PinnedHostBuffer or None): Optional reusable pinned host buffer.

        Returns:
            CompressedSlice or None: Staged compressed slice, or ``None`` if the slice or
            dataset must fall back to ``h5py``.
        """
        reader = self._get_reader()
        if reader is None:
            return None
        return reader.stage(slices, buf=buf)

    def decode_gpu(self, staged: CompressedSlice, *,
                   decoder: BitshuffleDecodeMan | None = None,
                   out: Any | None = None,
                   check: bool = True,
                   stream: Any | None = None) -> Any:
        """Upload and decode a ``CompressedSlice`` on the active CUDA device.

        Args:
            staged (CompressedSlice): Output of ``stage_gpu()``.
            decoder (BitshuffleDecodeMan or None): Reusable kernel manager; if ``None``,
                uses a lazy per-device manager owned by this proxy.
            out (cp.ndarray or None): Optional pre-allocated float32 output array.
            check (bool): Verify no block reported a header or LZ4 decode error.
            stream (cp.cuda.Stream or None): Optional CUDA stream for async decode.

        Returns:
            cp.ndarray: Decoded float32 array on the GPU.
        """
        require_cupy("HDF5DatasetProxy.decode_gpu")
        if decoder is None:
            dev_id = cp.cuda.Device().id
            decoder = self._decoders.get(dev_id)
            if decoder is None:
                from ..kernels.bitshuffle import BitshuffleDecodeMan
                decoder = BitshuffleDecodeMan()
                self._decoders[dev_id] = decoder
        return decoder.execute(staged, out=out, check=check, stream=stream)

    def read_gpu(self, slices: tuple[Any, ...], *,
                 decoder: BitshuffleDecodeMan | None = None,
                 out: Any | None = None) -> Any:
        """Read ``slices`` directly into a CuPy array, using GPU decompression when eligible.

        Falls back transparently to ``as_gpu(self._dataset[slices])`` if the file is not
        eligible bitshuffle+LZ4 float32 or if the slice uses a non-unit stride.

        Args:
            slices (tuple): Index tuple along ``(time, beam_id, frequency)``.
            decoder (BitshuffleDecodeMan or None): Optional reusable kernel manager.
            out (cp.ndarray or None): Optional pre-allocated output array (used only on
                the GPU decode path).

        Returns:
            cp.ndarray: Slice data in GPU memory.
        """
        require_cupy("DataArray.sel(space='gpu')")
        reader = self._get_reader()
        if reader is not None:
            with self._lock:
                if self._staging_buf is None:
                    self._staging_buf = PinnedHostBuffer()
                staged = reader.stage(slices, buf=self._staging_buf)
                if staged is not None:
                    return self.decode_gpu(staged, decoder=decoder, out=out)
        data = as_gpu(self._dataset[slices])
        if out is not None:
            out[...] = data
            return out
        return data

    def close(self) -> None:
        """Close the raw reader fd, worker pool, pinned buffer, and GPU decode workspaces."""
        with self._lock:
            reader, self._reader = self._reader, None
            buf, self._staging_buf = self._staging_buf, None
            decoders = list(self._decoders.values())
            self._decoders.clear()
        if reader is not None:
            reader.close()
        if buf is not None:
            buf.free()
        for dec in decoders:
            dec.free()


def from_h5(filename: str | os.PathLike,
            rdcc_nbytes: int = 128 * 1024 * 1024,
            rdcc_nslots: int = 10007,
            gpu_decompress: bool | str = 'auto') -> DataArray:
    """Create a DataArray from a HDF5 file.

    The file must hold a 'data' dataset of shape (time, beam_id, frequency) with sigproc
    header values (tstart in MJD, tsamp in s, fch1 and foff in MHz) as attributes. The
    file stays open, as ``DataArray.fh``, until ``DataArray.close()`` is called.

    Args:
        filename (str or PathLike): Path to h5 file (in filterbank-style format).
        rdcc_nbytes (int): HDF5 raw data chunk cache size in bytes (default 128 MiB).
            Allocated lazily by HDF5 for chunks actually read; sizing it above one
            coarse channel across all timesteps prevents repeated decompression when
            reading sub-coarse-channel gulps on the CPU.
        rdcc_nslots (int): Number of chunk-cache hash slots (prime; default 10007).
        gpu_decompress (bool or str): Enable direct GPU bitshuffle+LZ4 decompression on
            ``space='gpu'`` reads. ``'auto'`` (default) and ``True`` use GPU decoding
            whenever CuPy is available and the dataset is eligible; ``False`` always
            reads through ``h5py`` on the CPU.

    Returns:
        DataArray: DataArray backed by the HDF5 dataset (data are read on access), with
        dims ('time', 'beam_id', 'frequency') and units 'counts'.

    Raises:
        ValueError: If ``gpu_decompress`` is not ``'auto'``, ``True``, or ``False``.
    """
    if gpu_decompress not in ('auto', True, False):
        raise ValueError(f"from_h5: gpu_decompress must be 'auto', True or False, got {gpu_decompress!r}")

    filename = os.fspath(filename)
    h5 = h5py.File(filename, mode='r', rdcc_nbytes=rdcc_nbytes, rdcc_nslots=rdcc_nslots)
    try:
        raw_dset = h5['data']
        data: Any = (
            HDF5DatasetProxy(raw_dset, filename, gpu_decompress=gpu_decompress)
            if gpu_decompress
            else raw_dset
        )
        d = data_array_from_header(data, raw_dset.attrs, filename, default_source='')
        d.fh = h5
        return d
    except Exception:
        h5.close()
        raise
