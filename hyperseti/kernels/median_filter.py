"""Exact 1D sliding median CUDA kernel for float32 spectra (mode='nearest')."""
from __future__ import annotations

import cupy as cp
import numpy as np

from .kernel_manager import ceil_div

# 8 warps (256 threads) per block; each warp computes one output channel.
_WARPS_PER_BLOCK = 8
_BLOCK_SIZE = _WARPS_PER_BLOCK * 32

# Max window size using dynamic shared memory: (8 + 8192 - 1) * 4 = 32796 bytes (< 48 KiB).
MAX_SHARED_MEDIAN_WINDOW = 8192

_MEDIAN_1D_SRC = r'''
__device__ __forceinline__ unsigned int float_to_ordered(float f) {
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_to_float(unsigned int u) {
    unsigned int bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ unsigned int warp_select_kth(
    const unsigned int* __restrict__ keys, const int offset_k, const int W,
    int* hist, int rem, const int lane)
{
    unsigned int prefix = 0u;
    unsigned int mask = 0u;
    for (int pass = 0; pass < 8; pass++) {
        const int shift = 28 - 4 * pass;
        if (lane < 16) hist[lane] = 0;
        __syncwarp();

        for (int k = lane; k < W; k += 32) {
            const unsigned int key = keys[offset_k + k];
            if ((key & mask) == prefix) {
                const unsigned int nibble = (key >> shift) & 0xFu;
                const unsigned int active = __activemask();
                const unsigned int m = __match_any_sync(active, nibble);
                const int leader = __ffs(m) - 1;
                if (lane == leader) {
                    atomicAdd(&hist[nibble], __popc(m));
                }
            }
        }
        __syncwarp();

        const int c = (lane < 16) ? hist[lane] : 0;
        int inc = c;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= off && lane < 16) inc += v;
        }
        const int exc = inc - c;
        const unsigned int ge = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (inc > rem));
        const int chosen = __ffs(ge) - 1;
        const int chosen_exc = __shfl_sync(0xFFFFFFFFu, exc, chosen);
        const int chosen_cnt = __shfl_sync(0xFFFFFFFFu, c, chosen);
        rem -= chosen_exc;
        prefix |= ((unsigned int)chosen << shift);
        mask |= (0xFu << shift);

        if (chosen_cnt == 1) {
            unsigned int found = 0u;
            for (int k = lane; k < W; k += 32) {
                const unsigned int key = keys[offset_k + k];
                if ((key & mask) == prefix) {
                    found = key;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                found |= __shfl_down_sync(0xFFFFFFFFu, found, offset_off_unused);
            }
            return __shfl_sync(0xFFFFFFFFu, found, 0);
        }
    }
    return prefix;
}

extern "C" __global__
void medianFilter1DSharedKernel(const float* __restrict__ inp, float* __restrict__ out,
                                const int N, const int W)
{
    extern __shared__ unsigned int s_keys[];
    __shared__ int s_hist[8][16];

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int block_base = blockIdx.x * 8;
    const int half = W >> 1;
    const int tile_start = block_base - half;
    const int tile_len = 8 + W - 1;

    for (int j = threadIdx.x; j < tile_len; j += blockDim.x) {
        int idx = tile_start + j;
        if (idx < 0) idx = 0;
        else if (idx >= N) idx = N - 1;
        s_keys[j] = float_to_ordered(inp[idx]);
    }
    __syncthreads();

    const int i = block_base + warp_in_block;
    if (i >= N) return;

    // Matches scipy.ndimage.median_filter(..., mode='nearest'), which selects rank W // 2
    // for both odd and even window sizes.
    const unsigned int med_key = warp_select_kth(
        s_keys, warp_in_block, W, s_hist[warp_in_block], W >> 1, lane
    );
    if (lane == 0) {
        out[i] = ordered_to_float(med_key);
    }
}
'''.replace('offset_off_unused', 'off')

median_filter_1d_shared_kernel = cp.RawKernel(_MEDIAN_1D_SRC, 'medianFilter1DSharedKernel')


def median_filter_1d_gpu(arr: cp.ndarray, size: int) -> cp.ndarray:
    """Exact 1D sliding median on GPU for float32 arrays, matching scipy.ndimage.median_filter.

    Uses ``mode='nearest'`` boundary clamping and selects rank ``size // 2`` (matching
    ``scipy.ndimage.median_filter`` for both odd and even window sizes).

    Args:
        arr (cp.ndarray): 1D float32 CuPy array of finite values.
        size (int): Window size in samples (must satisfy ``1 <= size <= MAX_SHARED_MEDIAN_WINDOW``).

    Returns:
        cp.ndarray: 1D float32 CuPy array of the same length.
    """
    n = int(arr.shape[0])
    w = int(size)
    if n == 0 or w <= 1:
        return arr.astype(cp.float32, copy=True)
    if w > MAX_SHARED_MEDIAN_WINDOW:
        raise ValueError(f"median_filter_1d_gpu: size={w} exceeds MAX_SHARED_MEDIAN_WINDOW={MAX_SHARED_MEDIAN_WINDOW}")

    inp = cp.ascontiguousarray(arr, dtype=cp.float32)
    out = cp.empty(n, dtype=cp.float32)
    grid = (ceil_div(n, _WARPS_PER_BLOCK),)
    smem = (_WARPS_PER_BLOCK + w - 1) * 4
    median_filter_1d_shared_kernel(
        grid, (_BLOCK_SIZE,),
        (inp, out, np.int32(n), np.int32(w)),
        shared_mem=smem,
    )
    return out
