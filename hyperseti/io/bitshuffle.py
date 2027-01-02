"""CPU-side HDF5 bitshuffle + LZ4 chunk indexer and raw extent reader.

Inspects HDF5 filter 32008 (bitshuffle + LZ4) float32 datasets via ``chunk_iter`` and
reads compressed chunk extents directly with ``os.preadv`` / ``os.pread`` into a host
buffer. Full chunks skip CPU block-header walking altogether (handled on the GPU by
``walk_chunks``); partial sub-chunk reads (e.g. ``2^18`` gulps inside ``2^20`` chunks)
use a fast ``struct.unpack_from`` incremental prefix cache so sequential overlapping
gulps read each compressed block from disk only once.

This module never imports CuPy so CPU-only environments stay clean.
"""
from __future__ import annotations

import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..utils.log import get_logger

logger = get_logger('hyperseti.io.bitshuffle')

BITSHUFFLE_FILTER_ID = 32008
BITSHUFFLE_LZ4_COMP = 2
_BITSHUFFLE_HEADER_BYTES = 12           # 8-byte uncompressed size + 4-byte block size
_EXTENT_GAP_BYTES = 1 << 16             # coalesce disk reads separated by <= 64 KiB
_READ_CHUNK_BYTES = 1 << 22             # split large extents into 4 MiB parallel jobs
_PARALLEL_THRESHOLD_BYTES = 1 << 18     # avoid thread-pool overhead below 256 KiB
_DEFAULT_IO_THREADS = 8

_UNPACK_HDR = struct.Struct('>QI').unpack_from
_UNPACK_U32 = struct.Struct('>I').unpack_from


@dataclass(frozen=True)
class CompressedSlice:
    """Raw compressed bitshuffle+LZ4 payload and chunk descriptors for one 3D slice.

    Attributes:
        packed (np.ndarray): 1D ``uint8`` view of length ``total_bytes`` holding the
            raw compressed bytes read from disk.
        total_bytes (int): Valid byte length in ``packed``.
        chunk_desc (np.ndarray): ``(n_chunks, 10)`` C-contiguous ``int64`` descriptor
            table consumed by ``walk_chunks`` on the GPU.
        n_blocks (int): Total block slots across all chunks in ``chunk_desc``.
        n_blks_per_chunk (int): Number of bitshuffle blocks per full HDF5 chunk.
        blks_per_f (int): Blocks along the frequency axis per chunk row.
        blks_per_t (int): Blocks per time row inside a chunk (``cb * blks_per_f``).
        block_elems_full (int): Element count of a full bitshuffle block (typically 2048).
        last_block_elems (int): Element count of the final block in a chunk.
        expected_uncomp (int): Expected uncompressed byte size of a full chunk.
        t0, t1, b0, b1, f0, f1 (int): Normalized slice bounds along ``(time, beam, freq)``.
        out_shape (tuple[int, int, int]): Output ``(T, B, F)`` shape.
        source (str): Source filename (for error reporting).
    """

    packed: np.ndarray
    total_bytes: int
    chunk_desc: np.ndarray
    n_blocks: int
    n_blks_per_chunk: int
    blks_per_f: int
    blks_per_t: int
    block_elems_full: int
    last_block_elems: int
    expected_uncomp: int
    t0: int
    t1: int
    b0: int
    b1: int
    f0: int
    f1: int
    out_shape: tuple[int, int, int]
    source: str

    @property
    def n_chunks(self) -> int:
        """Number of HDF5 chunks contributing to this slice."""
        return int(self.chunk_desc.shape[0])

    @property
    def max_block_elems(self) -> int:
        """Maximum element count of any block in this slice."""
        return self.block_elems_full


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _lz4_block_bound(block_bytes: int) -> int:
    """Upper bound on one bitshuffle LZ4 block on disk (4-byte length prefix + LZ4 bound)."""
    return 4 + block_bytes + block_bytes // 255 + 16


def _pread_into(fd: int, path: str, view: memoryview, offset: int) -> None:
    """Read ``len(view)`` bytes at ``offset`` directly into ``view``."""
    size = len(view)
    done = 0
    if hasattr(os, 'preadv'):
        while done < size:
            k = os.preadv(fd, [view[done:]], offset + done)
            if not k:
                raise EOFError(f"{path}: unexpected EOF at byte {offset + done}")
            done += k
    elif hasattr(os, 'pread'):
        while done < size:
            chunk = os.pread(fd, size - done, offset + done)
            if not chunk:
                raise EOFError(f"{path}: unexpected EOF at byte {offset + done}")
            n = len(chunk)
            view[done:done + n] = chunk
            done += n
    else:  # pragma: no cover - non-POSIX fallback
        with open(path, 'rb', buffering=0) as fh:
            fh.seek(offset)
            while done < size:
                k = fh.readinto(view[done:])
                if not k:
                    raise EOFError(f"{path}: unexpected EOF at byte {offset + done}")
                done += k


class BitshuffleReader:
    """Direct compressed-chunk reader for HDF5 bitshuffle+LZ4 float32 datasets.

    Inspects the HDF5 chunk table once on creation. If the dataset is not an eligible
    3D little-endian float32 bitshuffle+LZ4 dataset, ``eligible`` is False and no raw
    file descriptor is opened.
    """

    def __init__(self, dataset: Any, filename: str, io_threads: int = _DEFAULT_IO_THREADS) -> None:
        """Inspect ``dataset`` and index its compressed chunks if eligible.

        Args:
            dataset (h5py.Dataset): Open 3D HDF5 dataset.
            filename (str): Path to the backing HDF5 file.
            io_threads (int): Worker threads for parallel extent reads (default 8).
        """
        self.filename = filename
        self.shape: tuple[int, ...] = tuple(int(x) for x in dataset.shape)
        self._io_threads = max(int(io_threads), 1)
        self._fd: int | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()
        self._walked: dict[int, np.ndarray] = {}

        self._table: np.ndarray | None = None
        self._chunks: tuple[int, int, int] = (0, 0, 0)
        self._block_elems: int = 0
        self._n_blks_per_chunk: int = 0
        self._blks_per_f: int = 0
        self._blks_per_t: int = 0
        self._last_block_elems: int = 0
        self._eligible: bool = False
        self._ineligible_reason: str | None = None

        self._init_index(dataset)

    @property
    def eligible(self) -> bool:
        """True if this dataset can be GPU-decoded via bitshuffle+LZ4."""
        return self._eligible

    @property
    def ineligible_reason(self) -> str | None:
        """Human-readable reason why GPU decoding is disabled, or ``None`` if eligible."""
        return self._ineligible_reason

    def _reject(self, reason: str) -> None:
        self._eligible = False
        self._ineligible_reason = reason
        logger.debug(f"GPU bitshuffle decode unavailable for {self.filename}: {reason}")

    def _init_index(self, dataset: Any) -> None:
        if dataset.ndim != 3:
            self._reject(f"expected 3D dataset, got {dataset.ndim}D")
            return
        if dataset.chunks is None:
            self._reject("dataset is not chunked")
            return
        if dataset.dtype != np.dtype('<f4'):
            self._reject(f"dtype is {dataset.dtype}, only little-endian float32 is supported")
            return

        filters = getattr(dataset, '_filters', None) or {}
        if list(filters) != [str(BITSHUFFLE_FILTER_ID)]:
            self._reject(f"filters are {list(filters)}, expected only ['{BITSHUFFLE_FILTER_ID}']")
            return
        cd_values = filters[str(BITSHUFFLE_FILTER_ID)]
        if len(cd_values) < 5 or int(cd_values[4]) != BITSHUFFLE_LZ4_COMP:
            self._reject(f"bitshuffle filter options {cd_values!r} are not LZ4")
            return

        block_elems = int(cd_values[3]) or (8192 // 4)
        if block_elems <= 0 or block_elems % 8 != 0:
            self._reject(f"unsupported bitshuffle block size {block_elems}")
            return

        ct, cb, cc = (int(x) for x in dataset.chunks)
        if cc % block_elems != 0 and not (ct == 1 and cb == 1 and cc % 8 == 0):
            self._reject(
                f"chunk shape {(ct, cb, cc)} with block_elems={block_elems} splits blocks across rows"
            )
            return

        rows: list[tuple[int, int, int, int, int, int]] = []
        dataset.id.chunk_iter(
            lambda c: rows.append((
                c.chunk_offset[0], c.chunk_offset[1], c.chunk_offset[2],
                c.byte_offset, c.size, c.filter_mask,
            ))
        )
        n_t, n_b, n_f = self.shape
        expected_chunks = _ceil_div(n_t, ct) * _ceil_div(n_b, cb) * _ceil_div(n_f, cc)
        if not rows or len(rows) != expected_chunks:
            self._reject(f"found {len(rows)} allocated chunks, expected {expected_chunks}")
            return

        tab = np.array(rows, dtype=np.int64)
        if tab[:, 5].any():
            self._reject("one or more chunks have non-zero HDF5 filter_mask")
            return

        self._table = tab[:, :5]
        self._chunks = (ct, cb, cc)
        self._block_elems = block_elems
        self._blks_per_f = _ceil_div(cc, block_elems)
        self._blks_per_t = cb * self._blks_per_f
        self._n_blks_per_chunk = ct * self._blks_per_t
        rem = (ct * cb * cc) % block_elems
        self._last_block_elems = rem if rem else block_elems
        self._eligible = True
        logger.debug(
            f"Indexed {len(tab)} bitshuffle+LZ4 chunks for {self.filename} "
            f"(chunks={self._chunks}, block_elems={block_elems})"
        )

    def _ensure_fd(self) -> int:
        if self._fd is None:
            with self._lock:
                if self._fd is None:
                    self._fd = os.open(self.filename, os.O_RDONLY)
        return self._fd

    def _ensure_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            with self._lock:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(max_workers=self._io_threads)
        return self._pool

    def _read_extents(self, fd: int, host: np.ndarray,
                      ext_lo: np.ndarray, ext_hi: np.ndarray, ext_at: np.ndarray) -> None:
        """Read coalesced file extents into ``host``, using threads only for larger reads."""
        jobs: list[tuple[int, int, int]] = []
        for lo, hi, at in zip(ext_lo.tolist(), ext_hi.tolist(), ext_at.tolist()):
            span = hi - lo
            for off in range(0, span, _READ_CHUNK_BYTES):
                jobs.append((lo + off, min(_READ_CHUNK_BYTES, span - off), at + off))

        view = memoryview(host)
        total = int(ext_at[-1])
        if len(jobs) == 1 or total < _PARALLEL_THRESHOLD_BYTES or self._io_threads == 1:
            for file_off, size, dst_off in jobs:
                _pread_into(fd, self.filename, view[dst_off:dst_off + size], file_off)
            return

        pool = self._ensure_pool()
        futures = [
            pool.submit(_pread_into, fd, self.filename, view[dst_off:dst_off + size], file_off)
            for file_off, size, dst_off in jobs
        ]
        for fut in futures:
            fut.result()

    def _empty_slice(self, t0: int, t1: int, b0: int, b1: int, f0: int, f1: int,
                     out_shape: tuple[int, int, int]) -> CompressedSlice:
        ct, cb, cc = self._chunks
        return CompressedSlice(
            packed=np.empty(0, dtype=np.uint8),
            total_bytes=0,
            chunk_desc=np.empty((0, 10), dtype=np.int64),
            n_blocks=0,
            n_blks_per_chunk=self._n_blks_per_chunk,
            blks_per_f=self._blks_per_f,
            blks_per_t=self._blks_per_t,
            block_elems_full=self._block_elems,
            last_block_elems=self._last_block_elems,
            expected_uncomp=ct * cb * cc * 4,
            t0=t0, t1=t1, b0=b0, b1=b1, f0=f0, f1=f1,
            out_shape=out_shape,
            source=self.filename,
        )

    def stage(self, slices: tuple[Any, ...], *, buf: Any | None = None) -> CompressedSlice | None:
        """Read the raw compressed bytes covering ``slices`` into host memory.

        For whole chunks, performs zero CPU block walking (all header validation and
        block offset expansion run on the GPU via ``walk_chunks``). For partial chunks,
        walks only the newly needed blocks with ``struct.unpack_from`` to maintain an
        incremental prefix cache so sequential overlapping gulps read each block once.

        Args:
            slices (tuple): 3-tuple of ``slice`` objects for ``(time, beam_id, frequency)``.
            buf (PinnedHostBuffer or None): Optional reusable host buffer (must provide
                ``reserve(nbytes) -> np.ndarray``). If ``None``, a plain NumPy array is
                allocated.

        Returns:
            CompressedSlice or None: Staged compressed chunks ready for
            ``BitshuffleDecodeMan.execute()``, or ``None`` if the dataset or slice is not
            eligible (caller should fall back to ``h5py``).

        Raises:
            ValueError: If a partial chunk's bitshuffle header or block chain is corrupt.
        """
        if not self._eligible or self._table is None:
            return None
        if not isinstance(slices, tuple) or len(slices) != 3:
            return None
        for sl in slices:
            if not isinstance(sl, slice) or sl.step not in (None, 1):
                return None

        n_t, n_b, n_f = self.shape
        t0, t1, _ = slices[0].indices(n_t)
        b0, b1, _ = slices[1].indices(n_b)
        f0, f1, _ = slices[2].indices(n_f)
        out_t, out_b, out_f = max(t1 - t0, 0), max(b1 - b0, 0), max(f1 - f0, 0)
        out_shape = (out_t, out_b, out_f)
        if out_t == 0 or out_b == 0 or out_f == 0:
            return self._empty_slice(t0, t1, b0, b1, f0, f1, out_shape)

        ct, cb, cc = self._chunks
        block_elems = self._block_elems
        n_blks = self._n_blks_per_chunk
        blks_per_f = self._blks_per_f
        blks_per_t = self._blks_per_t
        expected_uncomp = ct * cb * cc * 4
        expected_block_bytes = block_elems * 4

        tab = self._table
        mask = (
            (tab[:, 0] + ct > t0) & (tab[:, 0] < t1)
            & (tab[:, 1] + cb > b0) & (tab[:, 1] < b1)
            & (tab[:, 2] + cc > f0) & (tab[:, 2] < f1)
        )
        chunks = tab[mask]
        chunks = chunks[np.argsort(chunks[:, 3])]
        n_chunks = len(chunks)

        if ct == 1 and cb == 1:
            want_arr = np.clip(f0 - chunks[:, 2], 0, cc) // block_elems
            hi_arr = (np.clip(f1 - chunks[:, 2], 0, cc) + block_elems - 1) // block_elems
        else:
            t_lo_in = np.clip(t0 - chunks[:, 0], 0, ct)
            t_hi_in = np.clip(t1 - chunks[:, 0], 0, ct)
            want_arr = t_lo_in * blks_per_t
            hi_arr = t_hi_in * blks_per_t

        is_full_chunk = (want_arr == 0) & (hi_arr == n_blks)
        all_full = bool(np.all(is_full_chunk))

        if all_full:
            # Fast whole-chunk path: zero CPU walking, zero GIL contention.
            start = chunks[:, 3]
            size = chunks[:, 4]
            new_ext = np.empty(n_chunks, dtype=bool)
            new_ext[0] = True
            if n_chunks > 1:
                new_ext[1:] = (start[1:] - (start[:-1] + size[:-1])) > _EXTENT_GAP_BYTES
            first = np.flatnonzero(new_ext)
            last = np.concatenate([first[1:], [n_chunks]]) - 1
            ext_lo = start[first]
            ext_hi = start[last] + size[last]
            ext_at = np.concatenate([[0], np.cumsum(ext_hi - ext_lo)])
            total_bytes = int(ext_at[-1])

            host_full = buf.reserve(total_bytes) if buf is not None else np.empty(total_bytes, dtype=np.uint8)
            fd = self._ensure_fd()
            self._read_extents(fd, host_full, ext_lo, ext_hi, ext_at)
            host = host_full[:total_bytes]

            ext_idx = np.cumsum(new_ext) - 1
            at_arr = start - ext_lo[ext_idx] + ext_at[ext_idx]

            chunk_desc = np.empty((n_chunks, 10), dtype=np.int64)
            chunk_desc[:, 0] = at_arr
            chunk_desc[:, 1] = size
            chunk_desc[:, 2] = chunks[:, 0]
            chunk_desc[:, 3] = chunks[:, 1]
            chunk_desc[:, 4] = chunks[:, 2]
            chunk_desc[:, 5] = 0
            chunk_desc[:, 6] = 0
            chunk_desc[:, 7] = n_blks
            chunk_desc[:, 8] = 1
            chunk_desc[:, 9] = np.arange(n_chunks, dtype=np.int64) * n_blks
            return CompressedSlice(
                packed=host,
                total_bytes=total_bytes,
                chunk_desc=chunk_desc,
                n_blocks=int(n_chunks * n_blks),
                n_blks_per_chunk=n_blks,
                blks_per_f=blks_per_f,
                blks_per_t=blks_per_t,
                block_elems_full=block_elems,
                last_block_elems=self._last_block_elems,
                expected_uncomp=expected_uncomp,
                t0=t0, t1=t1, b0=b0, b1=b1, f0=f0, f1=f1,
                out_shape=out_shape,
                source=self.filename,
            )

        # Partial-chunk path: use incremental prefix cache so overlapping/sequential
        # gulps inside large chunks read each compressed block from disk only once.
        with self._lock:
            known_list = [self._walked.get(int(off)) for off in chunks[:, 3]]

        longest = _lz4_block_bound(expected_block_bytes)
        lo_arr = np.empty(n_chunks, dtype=np.int64)
        skip_arr = np.empty(n_chunks, dtype=np.int64)
        upto_arr = np.empty(n_chunks, dtype=np.int64)

        for idx in range(n_chunks):
            known = known_list[idx]
            w = int(want_arr[idx])
            h = int(hi_arr[idx])
            c_size = int(chunks[idx, 4])
            if is_full_chunk[idx] and known is None:
                lo_arr[idx] = 0
                skip_arr[idx] = 0
                upto_arr[idx] = c_size
            elif known is None:
                lo_arr[idx] = 0
                skip_arr[idx] = 0
                upto_arr[idx] = c_size if h == n_blks else min(c_size, _BITSHUFFLE_HEADER_BYTES + h * longest)
            else:
                k_last = len(known) - 1
                lo = w if w <= k_last else k_last
                lo_arr[idx] = lo
                skip_arr[idx] = int(known[lo])
                if h <= k_last:
                    upto_arr[idx] = int(known[h])
                elif h == n_blks:
                    upto_arr[idx] = c_size
                else:
                    upto_arr[idx] = min(c_size, int(known[k_last]) + (h - k_last) * longest)

        start = chunks[:, 3] + skip_arr
        size = upto_arr - skip_arr

        new_ext = np.empty(n_chunks, dtype=bool)
        new_ext[0] = True
        if n_chunks > 1:
            new_ext[1:] = (start[1:] - (start[:-1] + size[:-1])) > _EXTENT_GAP_BYTES
        first = np.flatnonzero(new_ext)
        last = np.concatenate([first[1:], [n_chunks]]) - 1
        ext_lo = start[first]
        ext_hi = start[last] + size[last]
        ext_at = np.concatenate([[0], np.cumsum(ext_hi - ext_lo)])
        total_read = int(ext_at[-1])

        host_full = buf.reserve(total_read) if buf is not None else np.empty(total_read, dtype=np.uint8)
        fd = self._ensure_fd()
        self._read_extents(fd, host_full, ext_lo, ext_hi, ext_at)
        host = host_full[:total_read]
        mv = memoryview(host)

        ext_idx = np.cumsum(new_ext) - 1
        at_arr = start - ext_lo[ext_idx] + ext_at[ext_idx]

        chunk_desc = np.empty((n_chunks, 10), dtype=np.int64)
        new_walks: dict[int, np.ndarray] = {}
        out_blk_base = 0
        max_needed_byte = 0

        for idx in range(n_chunks):
            c_t = int(chunks[idx, 0])
            c_b = int(chunks[idx, 1])
            c_f = int(chunks[idx, 2])
            c_off = int(chunks[idx, 3])
            w = int(want_arr[idx])
            h = int(hi_arr[idx])
            at = int(at_arr[idx])
            sz = int(size[idx])
            known = known_list[idx]

            # Any interior whole chunk without a walk cache goes straight to GPU walk_chunks
            if is_full_chunk[idx] and known is None:
                chunk_desc[idx] = (at, sz, c_t, c_b, c_f, 0, 0, n_blks, 1, out_blk_base)
                out_blk_base += n_blks
                if at + sz > max_needed_byte:
                    max_needed_byte = at + sz
                continue

            skip = int(skip_arr[idx])
            limit = at + sz

            if known is None:
                if at + _BITSHUFFLE_HEADER_BYTES > limit:
                    raise ValueError(f"{self.filename}: truncated bitshuffle chunk header")
                uncomp, hdr_blk = _UNPACK_HDR(mv, at)
                if uncomp != expected_uncomp or (hdr_blk != 0 and hdr_blk != expected_block_bytes):
                    raise ValueError(
                        f"{self.filename}: unexpected bitshuffle chunk header "
                        f"(uncomp={uncomp}, expected={expected_uncomp}, block_bytes={hdr_blk})"
                    )
                pos = at + _BITSHUFFLE_HEADER_BYTES
                offs = [_BITSHUFFLE_HEADER_BYTES]
                for _ in range(h):
                    if pos + 4 > limit:
                        raise ValueError(f"{self.filename}: truncated bitshuffle block length header")
                    pos += 4 + _UNPACK_U32(mv, pos)[0]
                    offs.append(pos - at)
                if pos > limit or (h == n_blks and pos != limit):
                    raise ValueError(f"{self.filename}: unexpected bitshuffle chunk layout")
                known = np.asarray(offs, dtype=np.int64)
                new_walks[c_off] = known
            else:
                k_last = len(known) - 1
                if h > k_last:
                    pos = at + (int(known[k_last]) - skip)
                    ext_offs = []
                    for _ in range(h - k_last):
                        if pos + 4 > limit:
                            raise ValueError(f"{self.filename}: truncated bitshuffle block length header")
                        pos += 4 + _UNPACK_U32(mv, pos)[0]
                        ext_offs.append(pos - at + skip)
                    if pos > limit or (h == n_blks and pos != limit):
                        raise ValueError(f"{self.filename}: unexpected bitshuffle chunk layout")
                    known = np.concatenate([known, np.asarray(ext_offs, dtype=np.int64)])
                    new_walks[c_off] = known

            at_want = at + (int(known[w]) - skip)
            span_want = int(known[h]) - int(known[w])
            chunk_desc[idx] = (at_want, span_want, c_t, c_b, c_f, w, w, h, 0, out_blk_base)
            out_blk_base += h - w
            if at_want + span_want > max_needed_byte:
                max_needed_byte = at_want + span_want

        if new_walks:
            with self._lock:
                for c_off, rel in new_walks.items():
                    existing = self._walked.get(c_off)
                    if existing is None or len(rel) > len(existing):
                        self._walked[c_off] = rel

        return CompressedSlice(
            packed=host[:max_needed_byte],
            total_bytes=max_needed_byte,
            chunk_desc=chunk_desc,
            n_blocks=out_blk_base,
            n_blks_per_chunk=n_blks,
            blks_per_f=blks_per_f,
            blks_per_t=blks_per_t,
            block_elems_full=block_elems,
            last_block_elems=self._last_block_elems,
            expected_uncomp=expected_uncomp,
            t0=t0, t1=t1, b0=b0, b1=b1, f0=f0, f1=f1,
            out_shape=out_shape,
            source=self.filename,
        )

    def close(self) -> None:
        """Close the raw file descriptor, worker pool, and walked-offset cache."""
        with self._lock:
            fd, self._fd = self._fd, None
            pool, self._pool = self._pool, None
            self._walked.clear()
        if pool is not None:
            pool.shutdown(wait=True)
        if fd is not None:
            os.close(fd)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
