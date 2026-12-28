""" CUDA kernel for one SumThreshold pass (hyperseti.processing.preprocess.flagging.sumthreshold)

GPU only: imports CuPy at module level. The NumPy reference is
``hyperseti.processing.preprocess.flagging.sumthreshold.sumthreshold_pass_numpy``.
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from .kernel_manager import ceil_div

ST_BLOCK = 256

sumthreshold_kernel = cp.RawKernel(r'''
extern "C" __global__
void sumThresholdPass(const float* __restrict__ z, const bool* __restrict__ mask_in,
                      bool* __restrict__ mask_out, const long long n_rows,
                      const long long n_cols, const int M, const double chi)
{
    /* One SumThreshold pass with window M along the rows of z (Offringa et al. 2010,
     as in AOFlagger): for every window of M consecutive samples, average the samples
     not flagged in mask_in; if that mean exceeds chi in absolute value, flag all M
     samples in mask_out. mask_out starts as a copy of mask_in, and threads only set
     flags, so overlapping windows need no synchronisation.

     z, mask_in, mask_out: (n_rows x n_cols), row-major. One thread per window start. */
    const long long n_win = n_cols - M + 1;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n_win <= 0 || idx >= n_rows * n_win) return;
    const long long row = idx / n_win;
    const long long start = row * n_cols + (idx - row * n_win);

    double sum = 0.0;
    int count = 0;
    for (int k = 0; k < M; ++k) {
        if (!mask_in[start + k]) {
            sum += (double)z[start + k];
            ++count;
        }
    }
    if (count > 0 && fabs(sum) > chi * count) {
        for (int k = 0; k < M; ++k) {
            mask_out[start + k] = true;
        }
    }
}
''', 'sumThresholdPass')


def sumthreshold_pass_gpu(z: cp.ndarray, mask_in: cp.ndarray, window: int, chi: float) -> cp.ndarray:
    """One SumThreshold pass along the last axis of a 2D CuPy array.

    Args:
        z (cp.ndarray): (n_rows, n_cols) data in units of the noise.
        mask_in (cp.ndarray): (n_rows, n_cols) boolean flags from earlier passes; their
            samples are left out of the window means.
        window (int): Window length M (samples).
        chi (float): Threshold on the absolute window mean.

    Returns:
        cp.ndarray: New boolean mask: ``mask_in`` plus every window whose mean exceeds chi.
    """
    z = cp.ascontiguousarray(z, dtype=cp.float32)
    mask_in = cp.ascontiguousarray(mask_in, dtype=cp.bool_)
    mask_out = mask_in.copy()
    n_rows, n_cols = z.shape
    n_win = n_cols - int(window) + 1
    if n_win <= 0 or n_rows == 0:
        return mask_out
    total = n_rows * n_win
    sumthreshold_kernel(
        (ceil_div(total, ST_BLOCK),), (ST_BLOCK,),
        (z, mask_in, mask_out, np.int64(n_rows), np.int64(n_cols), np.int32(window), np.float64(chi)),
    )
    return mask_out
