"""CUDA kernel manager for HDF5 bitshuffle + LZ4 decompression.

Decodes raw HDF5 filter 32008 (bitshuffle + LZ4) float32 chunks directly into a
3D ``(time, beam_id, frequency)`` CuPy array:
  1. ``walk_chunks`` (1 thread per chunk) validates headers and expands chunk
     descriptors into per-block offset/size/destination tables on the GPU.
  2. ``lz4_blocks`` (1 thread per block) decompresses LZ4 bit-plane blocks.
  3. ``unshuffle_f32`` (1 CUDA block per bitshuffle block) transposes 32 bit planes
     directly into the sliced output with edge-channel clipping.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cupy as cp
import numpy as np

from ..utils.gpu import PinnedHostBuffer
from ..utils.log import get_logger
from .kernel_manager import KernelManager, ceil_div

if TYPE_CHECKING:
    from ..io.bitshuffle import CompressedSlice

logger = get_logger('hyperseti.kernels.bitshuffle')

# Threads per block for each decode stage
WALK_THREADS = 64
LZ4_THREADS = 64
UNSHUFFLE_THREADS = 64

_BITSHUFFLE_SRC = r'''
// Walk bitshuffle+LZ4 chunk headers on the GPU (one thread per chunk) and populate
// per-block metadata arrays directly in device memory.
// chunk_desc has 10 int64 columns per chunk:
//   [0] at_in_packed  [1] span_bytes  [2] chunk_t  [3] chunk_b  [4] chunk_f
//   [5] lo_blk        [6] want_blk    [7] hi_blk   [8] from_hdr [9] out_blk_base
extern "C" __global__ void walk_chunks(
    const unsigned char* __restrict__ src,
    const long long* __restrict__ chunk_desc,
    const int n_chunks,
    const int n_blks_per_chunk,
    const int blks_per_f,
    const int blks_per_t,
    const int block_elems_full,
    const int last_block_elems,
    const long long expected_uncomp,
    const int expected_block_bytes,
    const int t0, const int t1,
    const int b0, const int b1,
    const int f0, const int f1,
    const int out_b, const int out_f,
    long long* __restrict__ offsets,
    int* __restrict__ csizes,
    int* __restrict__ block_elems,
    long long* __restrict__ dst_row_base,
    int* __restrict__ block_f0,
    int* __restrict__ bad)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_chunks) return;

    const long long* d = chunk_desc + (size_t)c * 10u;
    const long long at = d[0];
    const long long span = d[1];
    const int c_t = (int)d[2];
    const int c_b = (int)d[3];
    const int c_f = (int)d[4];
    const int lo_blk = (int)d[5];
    const int want_blk = (int)d[6];
    const int hi_blk = (int)d[7];
    const int from_hdr = (int)d[8];
    const long long out_base = d[9];
    const long long limit = at + span;

    // Zero output slots first so an early error or filtered-out block is safely skipped
    for (int k = want_blk; k < hi_blk; ++k) {
        block_elems[out_base + (k - want_blk)] = 0;
    }

    long long pos = at;
    if (from_hdr) {
        if (pos + 12 > limit) {
            atomicAdd(bad, 1);
            return;
        }
        unsigned long long uncomp = 0ull;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uncomp = (uncomp << 8) | (unsigned long long)src[pos + j];
        }
        const unsigned int hdr_blk =
            ((unsigned int)src[pos + 8] << 24)
            | ((unsigned int)src[pos + 9] << 16)
            | ((unsigned int)src[pos + 10] << 8)
            | (unsigned int)src[pos + 11];
        if ((long long)uncomp != expected_uncomp
            || (hdr_blk != 0u && (int)hdr_blk != expected_block_bytes)) {
            atomicAdd(bad, 1);
            return;
        }
        pos += 12;
    }

    for (int k = lo_blk; k < hi_blk; ++k) {
        if (pos + 4 > limit) {
            atomicAdd(bad, 1);
            return;
        }
        const unsigned int blen =
            ((unsigned int)src[pos] << 24)
            | ((unsigned int)src[pos + 1] << 16)
            | ((unsigned int)src[pos + 2] << 8)
            | (unsigned int)src[pos + 3];
        const long long payload = pos + 4;
        const long long next_pos = payload + (long long)blen;
        if (next_pos > limit) {
            atomicAdd(bad, 1);
            return;
        }

        if (k >= want_blk) {
            const int elems = (k == n_blks_per_chunk - 1) ? last_block_elems : block_elems_full;
            const int t_abs = c_t + k / blks_per_t;
            const int rem_t = k % blks_per_t;
            const int b_abs = c_b + rem_t / blks_per_f;
            const int f_abs = c_f + (rem_t % blks_per_f) * block_elems_full;
            if (t_abs >= t0 && t_abs < t1
                && b_abs >= b0 && b_abs < b1
                && f_abs + elems > f0 && f_abs < f1) {
                const long long out_i = out_base + (k - want_blk);
                offsets[out_i] = payload;
                csizes[out_i] = (int)blen;
                block_elems[out_i] = elems;
                dst_row_base[out_i] =
                    ((long long)(t_abs - t0) * (long long)out_b + (long long)(b_abs - b0))
                    * (long long)out_f;
                block_f0[out_i] = f_abs - f0;
            }
        }
        pos = next_pos;
    }

    if (hi_blk == n_blks_per_chunk && pos != limit) {
        atomicAdd(bad, 1);
    }
}

// Decode LZ4-compressed bitshuffle blocks in parallel (one thread per block).
// Each active block i writes block_elems[i] * 4 bytes into out + i * max_block_bytes.
// `src` must have at least 8 bytes of readable tail padding past the last block
// for aligned funnel-shift word loads.
extern "C" __global__ void lz4_blocks(
    const unsigned char* __restrict__ src,
    const long long* __restrict__ offset,
    const int* __restrict__ csize,
    const int* __restrict__ block_elems,
    const int nblocks,
    const int max_block_bytes,
    unsigned char* __restrict__ out,
    int* __restrict__ bad)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblocks) return;
    const int elems = block_elems[i];
    if (elems <= 0) return;

    const unsigned char* s = src + offset[i];
    const unsigned char* const end = s + csize[i];
    unsigned char* const base = out + (size_t)i * (size_t)max_block_bytes;
    unsigned char* d = base;
    unsigned char* const dend = base + (size_t)elems * 4u;

    while (s < end) {
        const unsigned int token = *s++;
        unsigned int len = token >> 4;
        if (len == 15u) {
            unsigned int b;
            do {
                if (s >= end) { atomicAdd(bad, 1); return; }
                b = *s++;
                len += b;
            } while (b == 255u);
        }
        if (len > (size_t)(end - s) || len > (size_t)(dend - d)) {
            atomicAdd(bad, 1);
            return;
        }
        while (len && ((size_t)d & 3u)) {
            *d++ = *s++;
            --len;
        }
        // Funnel-shift word copies accelerate long literal runs of radiometer noise bits
        const unsigned int sh = 8u * (unsigned int)((size_t)s & 3u);
        const unsigned int* sw = (const unsigned int*)((size_t)s & ~(size_t)3u);
        unsigned int w0 = (len >= 8u) ? *sw : 0u;
        while (len >= 8u) {
            const unsigned int w1 = sw[1];
            *(unsigned int*)d = __funnelshift_r(w0, w1, sh);
            w0 = w1;
            ++sw;
            d += 4;
            s += 4;
            len -= 4u;
        }
        while (len) {
            *d++ = *s++;
            --len;
        }
        if (s >= end) break;                                // final sequence has no match

        if (s + 2 > end) {
            atomicAdd(bad, 1);
            return;
        }
        const unsigned int dist = (unsigned int)s[0] | ((unsigned int)s[1] << 8);
        s += 2;

        unsigned int m = token & 15u;
        if (m == 15u) {
            unsigned int b;
            do {
                if (s >= end) { atomicAdd(bad, 1); return; }
                b = *s++;
                m += b;
            } while (b == 255u);
        }
        m += 4u;
        if (dist == 0u || dist > (size_t)(d - base) || m > (size_t)(dend - d)) {
            atomicAdd(bad, 1);
            return;
        }
        if (dist >= 4u || dist == 1u) {
            while (m && ((size_t)d & 3u)) {
                *d = *(d - dist);
                ++d;
                --m;
            }
            if (dist == 1u) {
                const unsigned int v = 0x01010101u * (unsigned int)(*(d - 1));
                while (m >= 4u) {
                    *(unsigned int*)d = v;
                    d += 4;
                    m -= 4u;
                }
            } else if ((dist & 3u) == 0u) {
                while (m >= 4u) {
                    *(unsigned int*)d = *(const unsigned int*)(d - dist);
                    d += 4;
                    m -= 4u;
                }
            }
        }
        while (m) {
            *d = *(d - dist);
            ++d;
            --m;
        }
    }
    if (d != dend) {
        atomicAdd(bad, 1);
    }
}

// Transpose 32 bit planes per float32 block directly into a (T, B, F) output slice.
// Each CUDA block handles one bitshuffle block; out-of-range edge channels are clipped.
extern "C" __global__ void unshuffle_f32(
    const unsigned char* __restrict__ planes,
    const int* __restrict__ block_elems,
    const long long* __restrict__ dst_row_base,
    const int* __restrict__ block_f0,
    const int max_block_bytes,
    const int out_F,
    float* __restrict__ out)
{
    const int i = blockIdx.x;
    const int elems = block_elems[i];
    if (elems <= 0) return;

    const int stride = elems >> 3;                          // bytes per bit plane (elems % 8 == 0)
    const unsigned char* p = planes + (size_t)i * (size_t)max_block_bytes;
    const long long row_base = dst_row_base[i];
    const int f0 = block_f0[i];

    for (int byte = threadIdx.x; byte < stride; byte += blockDim.x) {
        const int f_base = f0 + (byte << 3);
        if (f_base + 7 < 0 || f_base >= out_F) continue;

        unsigned int pl[32];
        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            pl[b] = p[b * stride + byte];
        }

        if (f_base >= 0 && f_base + 7 < out_F) {
            float* dst = out + row_base + f_base;
            #pragma unroll
            for (int bit = 0; bit < 8; ++bit) {
                unsigned int v = 0u;
                #pragma unroll
                for (int b = 0; b < 32; ++b) {
                    v |= ((pl[b] >> bit) & 1u) << b;
                }
                dst[bit] = __uint_as_float(v);
            }
        } else {
            for (int bit = 0; bit < 8; ++bit) {
                const int f_out = f_base + bit;
                if (f_out >= 0 && f_out < out_F) {
                    unsigned int v = 0u;
                    #pragma unroll
                    for (int b = 0; b < 32; ++b) {
                        v |= ((pl[b] >> bit) & 1u) << b;
                    }
                    out[row_base + f_out] = __uint_as_float(v);
                }
            }
        }
    }
}
'''

# Cache compiled RawModule per CUDA device ID so multi-GPU never shares handles across contexts
_MODULES: dict[int, cp.RawModule] = {}


def _get_module() -> cp.RawModule:
    """Return the compiled bitshuffle RawModule for the active CUDA device."""
    dev_id = cp.cuda.Device().id
    mod = _MODULES.get(dev_id)
    if mod is None:
        mod = cp.RawModule(code=_BITSHUFFLE_SRC)
        _MODULES[dev_id] = mod
    return mod


class BitshuffleDecodeMan(KernelManager):
    """GPU kernel manager for HDF5 bitshuffle + LZ4 decompression.

    Reuses GPU staging, descriptor, and bit-plane workspace buffers across slices so
    streaming gulps avoids per-gulp CuPy allocation churn. Supports both synchronous
    ``execute()`` and asynchronous stream execution for overlapping H2D + decode with
    downstream GPU kernels.
    """

    def __init__(self) -> None:
        super().__init__('bitshuffle_decode')
        self._packed_cap: int = 0
        self._chunks_cap: int = 0
        self._blocks_cap: int = 0
        self._max_block_elems: int = 0
        self._pinned_desc = PinnedHostBuffer()
        self._pinned_bad = PinnedHostBuffer()

    def init(self, packed_bytes: int, n_blocks: int, max_block_elems: int,
             n_chunks: int = 1) -> None:
        """Ensure GPU workspace can hold at least the requested slice size.

        All workspace buffers are allocated on the caller's current (default) stream so
        running ``execute(..., stream=xfer_stream)`` never grows a per-stream CuPy pool.

        Args:
            packed_bytes (int): Compressed payload size in bytes.
            n_blocks (int): Number of bitshuffle+LZ4 block slots.
            max_block_elems (int): Maximum elements in any block (typically 2048).
            n_chunks (int): Number of HDF5 chunks described in ``chunk_desc``.
        """
        packed_bytes = max(int(packed_bytes), 1)
        n_blocks = max(int(n_blocks), 1)
        max_block_elems = max(int(max_block_elems), 8)
        n_chunks = max(int(n_chunks), 1)

        if packed_bytes > self._packed_cap or 'packed' not in self.workspace:
            cap = int(packed_bytes * 1.1) + 64
            self.workspace['packed'] = cp.empty(cap + 8, dtype=cp.uint8)
            self._packed_cap = cap

        if n_chunks > self._chunks_cap or 'chunk_desc' not in self.workspace:
            c_cap = max(n_chunks, self._chunks_cap)
            self.workspace['chunk_desc'] = cp.empty((c_cap, 10), dtype=cp.int64)
            self._chunks_cap = c_cap

        need_blocks = (
            n_blocks > self._blocks_cap
            or max_block_elems > self._max_block_elems
            or 'planes' not in self.workspace
        )
        if need_blocks:
            b_cap = max(n_blocks, self._blocks_cap)
            elem_cap = max(max_block_elems, self._max_block_elems)
            self.workspace['planes'] = cp.empty(b_cap * elem_cap * 4, dtype=cp.uint8)
            self.workspace['offsets'] = cp.empty(b_cap, dtype=cp.int64)
            self.workspace['csizes'] = cp.empty(b_cap, dtype=cp.int32)
            self.workspace['block_elems'] = cp.empty(b_cap, dtype=cp.int32)
            self.workspace['dst_row_base'] = cp.empty(b_cap, dtype=cp.int64)
            self.workspace['block_f0'] = cp.empty(b_cap, dtype=cp.int32)
            self._blocks_cap = b_cap
            self._max_block_elems = elem_cap

        if 'bad' not in self.workspace:
            self.workspace['bad'] = cp.zeros(1, dtype=cp.int32)

        self._grid = (n_blocks, 1, 1)
        self._block = (UNSHUFFLE_THREADS, 1, 1)

    def free(self) -> None:
        """Drop GPU workspace and pinned descriptor/flag buffers."""
        super().free()
        self._packed_cap = 0
        self._chunks_cap = 0
        self._blocks_cap = 0
        self._max_block_elems = 0
        self._pinned_desc.free()
        self._pinned_bad.free()

    def check_error(self, source: str) -> None:
        """Raise ``ValueError`` if the last completed decode flagged corrupt block data.

        Must be called after the stream or event of the corresponding ``execute()`` has
        synchronized.

        Args:
            source (str): Source filename for the error message.

        Raises:
            ValueError: If one or more blocks reported a header or LZ4 decode error.
        """
        if self._pinned_bad.nbytes >= 4:
            n_bad = int(self._pinned_bad.reserve(4)[:4].view(np.int32)[0])
            if n_bad:
                raise ValueError(
                    f"{source}: {n_bad} corrupt bitshuffle+LZ4 block(s) during GPU decode"
                )

    def execute(self, staged: CompressedSlice, out: cp.ndarray | None = None,
                check: bool = True, stream: Any | None = None) -> cp.ndarray:
        """Upload a staged compressed slice and decode it to float32 on the GPU.

        Args:
            staged (CompressedSlice): Staged raw chunk bytes and chunk descriptors from
                ``BitshuffleReader.stage()``.
            out (cp.ndarray or None): Optional pre-allocated C-contiguous float32 output
                array of shape ``staged.out_shape``. When ``None``, a new CuPy array is
                allocated on the default stream and returned.
            check (bool): Synchronize and verify no block reported a header or LZ4 decode
                error (default True). Set ``False`` when overlapping on ``stream`` and
                call ``check_error(staged.source)`` after the stream/event finishes.
            stream (cp.cuda.Stream or None): Optional CUDA stream for async H2D + decode.
                When ``None``, runs on the current stream.

        Returns:
            cp.ndarray: Decoded float32 array of shape ``staged.out_shape``.

        Raises:
            ValueError: If ``out`` has an incompatible shape/dtype/layout or if ``check``
                is True and the GPU decoder detects corrupt compressed data.
        """
        out_shape = staged.out_shape
        if out is None:
            out = cp.empty(out_shape, dtype=cp.float32)
        else:
            if out.shape != out_shape:
                raise ValueError(f"out.shape {out.shape} does not match expected {out_shape}")
            if out.dtype != cp.float32:
                raise ValueError(f"out.dtype must be float32, got {out.dtype}")
            if not out.flags.c_contiguous:
                raise ValueError("out must be C-contiguous")

        n_blocks = staged.n_blocks
        n_chunks = staged.n_chunks
        if n_blocks == 0 or n_chunks == 0 or 0 in out_shape:
            if self._pinned_bad.nbytes >= 4:
                self._pinned_bad.reserve(4)[:4].view(np.int32)[0] = 0
            return out

        total_bytes = staged.total_bytes
        max_block_elems = staged.max_block_elems
        self.init(total_bytes, n_blocks, max_block_elems, n_chunks=n_chunks)
        max_block_bytes = self._max_block_elems * 4

        # Copy compact chunk descriptors into a tiny pinned buffer so both H2D transfers
        # use async pinned DMA without stalling on driver staging buffers.
        desc_nbytes = staged.chunk_desc.nbytes
        pinned_desc = self._pinned_desc.reserve(desc_nbytes)[:desc_nbytes].view(np.int64).reshape(n_chunks, 10)
        np.copyto(pinned_desc, staged.chunk_desc)
        bad_host = self._pinned_bad.reserve(4)[:4].view(np.int32)
        bad_host[0] = 0

        ws = self.workspace
        mod = _get_module()
        walk_kernel = mod.get_function('walk_chunks')
        lz4_kernel = mod.get_function('lz4_blocks')
        unshuffle_kernel = mod.get_function('unshuffle_f32')

        def _enqueue(exec_stream) -> None:
            ws['packed'][:total_bytes].set(staged.packed[:total_bytes], stream=exec_stream)
            ws['chunk_desc'][:n_chunks].set(pinned_desc, stream=exec_stream)
            ws['bad'].fill(0)

            walk_kernel(
                (ceil_div(n_chunks, WALK_THREADS),),
                (WALK_THREADS,),
                (
                    ws['packed'],
                    ws['chunk_desc'],
                    np.int32(n_chunks),
                    np.int32(staged.n_blks_per_chunk),
                    np.int32(staged.blks_per_f),
                    np.int32(staged.blks_per_t),
                    np.int32(staged.block_elems_full),
                    np.int32(staged.last_block_elems),
                    np.int64(staged.expected_uncomp),
                    np.int32(staged.block_elems_full * 4),
                    np.int32(staged.t0), np.int32(staged.t1),
                    np.int32(staged.b0), np.int32(staged.b1),
                    np.int32(staged.f0), np.int32(staged.f1),
                    np.int32(out_shape[1]), np.int32(out_shape[2]),
                    ws['offsets'],
                    ws['csizes'],
                    ws['block_elems'],
                    ws['dst_row_base'],
                    ws['block_f0'],
                    ws['bad'],
                ),
            )
            lz4_kernel(
                (ceil_div(n_blocks, LZ4_THREADS),),
                (LZ4_THREADS,),
                (
                    ws['packed'],
                    ws['offsets'],
                    ws['csizes'],
                    ws['block_elems'],
                    np.int32(n_blocks),
                    np.int32(max_block_bytes),
                    ws['planes'],
                    ws['bad'],
                ),
            )
            unshuffle_kernel(
                (n_blocks,),
                (UNSHUFFLE_THREADS,),
                (
                    ws['planes'],
                    ws['block_elems'],
                    ws['dst_row_base'],
                    ws['block_f0'],
                    np.int32(max_block_bytes),
                    np.int32(out_shape[2]),
                    out,
                ),
            )
            ws['bad'].get(stream=exec_stream, out=bad_host)

        if stream is not None:
            # Ensure default stream has finished using any recycled pool block for `out`
            alloc_ev = cp.cuda.Event()
            alloc_ev.record()
            stream.wait_event(alloc_ev)
            with stream:
                _enqueue(stream)
            if check:
                stream.synchronize()
                self.check_error(staged.source)
        else:
            cur_stream = cp.cuda.get_current_stream()
            _enqueue(cur_stream)
            if check:
                cur_stream.synchronize()
                self.check_error(staged.source)

        return out
