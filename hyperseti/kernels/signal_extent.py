from __future__ import annotations

import cupy as cp
import numpy as np

from .kernel_manager import KernelManager, ceil_div

EXTENT_BLOCK = 256

signal_extent_kernel = cp.RawKernel(r'''
__device__ __forceinline__ float _eval_filtered(
    const float* __restrict__ row_ptr, const int F, const int f,
    const int boxcar, const int S)
{
    const int L = boxcar + S - 1;
    if (L <= 1) return row_ptr[f];
    const int start = boxcar / 2 + S / 2;
    const int min_bs = min(boxcar, S);
    float acc = 0.0f, wsq = 0.0f;
    for (int k = 0; k < L; k++) {
        const int c = f - start + k;
        if (c < 0 || c >= F) continue;
        const float w = (float)min(min(k + 1, L - k), min_bs);
        acc += w * row_ptr[c];
        wsq += w * w;
    }
    return (wsq > 0.0f) ? (acc * rsqrtf(wsq)) : 0.0f;
}

extern "C" __global__
void signalExtentKernel(const float* __restrict__ data,
                        const int* __restrict__ n_smear,
                        const int* __restrict__ didx,
                        const int* __restrict__ bidx,
                        const int* __restrict__ gidx,
                        int* __restrict__ edge_l,
                        int* __restrict__ edge_u,
                        const int D, const int B, const int F,
                        const float threshold, const int max_extent,
                        const int boxcar, const int has_filter,
                        const int N)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    const int d0 = didx[tid];
    const int p0 = bidx[tid];
    const int g0 = gidx[tid];
    const float* __restrict__ row_ptr = data + ((long long)d0 * B + p0) * F;
    const int S = (has_filter && n_smear != nullptr) ? max(n_smear[d0], 1) : 1;

    const int stop_u = min(g0 + max_extent, F);
    int eu = stop_u - g0;
    for (int f = g0; f < stop_u; f++) {
        const float val = has_filter ? _eval_filtered(row_ptr, F, f, boxcar, S) : row_ptr[f];
        if (!(val > threshold)) {
            eu = f - g0;
            break;
        }
    }

    const int start_l = max(g0 - max_extent, 0);
    int el = start_l - g0;
    for (int f = g0; f >= start_l; f--) {
        const float val = has_filter ? _eval_filtered(row_ptr, F, f, boxcar, S) : row_ptr[f];
        if (!(val > threshold)) {
            el = f - g0;
            break;
        }
    }

    edge_l[tid] = el;
    edge_u[tid] = eu;
}
''', 'signalExtentKernel')


class SignalExtentMan(KernelManager):
    """Kernel manager for measuring per-hit channel extents in dedoppler space."""

    def __init__(self) -> None:
        """Create the manager; workspace capacity grows as needed on ``init()``."""
        super().__init__('SignalExtentMan')
        self.N_hits = None

    def init(self, N_hits: int) -> None:
        """Ensure GPU buffers hold at least ``N_hits`` hit entries.

        Args:
            N_hits (int): Number of hits in the batch.
        """
        N_hits = max(int(N_hits), 0)
        cap = 0 if not self.workspace or self.N_hits is None else self.N_hits
        if N_hits > cap or not self.workspace:
            self.workspace.clear()
            alloc = max(N_hits, 1)
            for key in ('didx', 'bidx', 'gidx', 'edge_l', 'edge_u'):
                self.workspace[key] = cp.empty(alloc, dtype=cp.int32)
            self.workspace['_dummy_i32'] = cp.ones(1, dtype=cp.int32)
            self.N_hits = alloc
        n_grid = ceil_div(max(N_hits, 1), EXTENT_BLOCK)
        self._grid = (int(n_grid), 1, 1)
        self._block = (EXTENT_BLOCK, 1, 1)

    def execute(self, d_gpu: cp.ndarray, didx: np.ndarray | cp.ndarray,
                bidx: np.ndarray | cp.ndarray, gidx: np.ndarray | cp.ndarray,
                threshold: float, max_extent: int,
                check_peak: bool = True,
                n_smear_gpu: cp.ndarray | None = None,
                boxcar_size: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Measure lower and upper channel extents for all hits on the GPU.

        Args:
            d_gpu (cp.ndarray): Dedoppler array, shape ``(D, B, F)``, float32.
            didx (np.ndarray or cp.ndarray): Drift-trial index per hit, shape ``(N,)``.
            bidx (np.ndarray or cp.ndarray): Beam index per hit, shape ``(N,)``.
            gidx (np.ndarray or cp.ndarray): Local channel index per hit, shape ``(N,)``.
            threshold (float): S/N level that defines the signal edge.
            max_extent (int): Maximum number of channels to scan on each side.
            check_peak (bool): Verify every hit peak is >= threshold (set False when
                callers such as ``hitsearch`` already filtered peaks > threshold).
            n_smear_gpu (cp.ndarray or None): Optional per-drift smearing widths (length D)
                for evaluating the matched filter on the fly on unfiltered ``d_gpu``.
            boxcar_size (int): Signal-width boxcar used with ``n_smear_gpu``.

        Returns:
            tuple[np.ndarray, np.ndarray]: int32 ``(edge_l, edge_u)`` per hit.

        Raises:
            RuntimeError: If ``check_peak`` is True and any hit's peak value is below
                ``threshold`` or NaN.
        """
        n_hits = len(didx)
        if n_hits == 0:
            return np.zeros(0, dtype='int32'), np.zeros(0, dtype='int32')
        if self.N_hits is None or not self.workspace or n_hits > self.N_hits:
            self.init(n_hits)

        d_gpu = cp.ascontiguousarray(d_gpu, dtype=cp.float32)
        D, B, F = d_gpu.shape
        ws = self.workspace
        edge_l_g = ws['edge_l'][:n_hits]
        edge_u_g = ws['edge_u'][:n_hits]

        if isinstance(didx, cp.ndarray) and didx.dtype == cp.int32 and didx.flags.c_contiguous:
            didx_g = didx
        else:
            didx_g = ws['didx'][:n_hits]
            didx_g[...] = cp.asarray(didx, dtype=cp.int32)
        if isinstance(bidx, cp.ndarray) and bidx.dtype == cp.int32 and bidx.flags.c_contiguous:
            bidx_g = bidx
        else:
            bidx_g = ws['bidx'][:n_hits]
            bidx_g[...] = cp.asarray(bidx, dtype=cp.int32)
        if isinstance(gidx, cp.ndarray) and gidx.dtype == cp.int32 and gidx.flags.c_contiguous:
            gidx_g = gidx
        else:
            gidx_g = ws['gidx'][:n_hits]
            gidx_g[...] = cp.asarray(gidx, dtype=cp.int32)

        has_filter = 1 if (n_smear_gpu is not None or int(boxcar_size) > 1) else 0
        smear_arg = cp.ascontiguousarray(n_smear_gpu, dtype=cp.int32) if n_smear_gpu is not None else None

        if check_peak and not has_filter:
            peak_vals = d_gpu[didx_g, bidx_g, gidx_g]
            if bool((~(peak_vals >= threshold)).any()):
                raise RuntimeError("Signal < threshold. Check indexing is correct")

        grid = (ceil_div(n_hits, EXTENT_BLOCK), 1, 1)
        signal_extent_kernel(
            grid, (EXTENT_BLOCK, 1, 1),
            (d_gpu, smear_arg, didx_g, bidx_g, gidx_g, edge_l_g, edge_u_g,
             np.int32(D), np.int32(B), np.int32(F),
             np.float32(threshold), np.int32(max_extent),
             np.int32(max(int(boxcar_size), 1)), np.int32(has_filter), np.int32(n_hits)),
        )
        edges = cp.asnumpy(cp.stack((edge_l_g, edge_u_g)))
        return edges[0], edges[1]
