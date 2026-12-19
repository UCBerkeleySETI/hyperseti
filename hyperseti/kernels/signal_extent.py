from __future__ import annotations

import cupy as cp
import numpy as np

from .kernel_manager import KernelManager, ceil_div

EXTENT_BLOCK = 256

signal_extent_kernel = cp.RawKernel(r'''
extern "C" __global__
void signalExtentKernel(const float* __restrict__ data,
                        const int* __restrict__ didx,
                        const int* __restrict__ bidx,
                        const int* __restrict__ gidx,
                        int* __restrict__ edge_l,
                        int* __restrict__ edge_u,
                        const int D, const int B, const int F,
                        const float threshold, const int max_extent,
                        const int N)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    const int d0 = didx[tid];
    const int p0 = bidx[tid];
    const int g0 = gidx[tid];
    const long long row = ((long long)d0 * B + p0) * F;

    const int stop_u = min(g0 + max_extent, F);
    int eu = stop_u - g0;
    for (int f = g0; f < stop_u; f++) {
        if (!(data[row + f] > threshold)) {
            eu = f - g0;
            break;
        }
    }

    const int start_l = max(g0 - max_extent, 0);
    int el = start_l - g0;
    for (int f = g0; f >= start_l; f--) {
        if (!(data[row + f] > threshold)) {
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
            self.N_hits = alloc
        n_grid = ceil_div(max(N_hits, 1), EXTENT_BLOCK)
        self._grid = (int(n_grid), 1, 1)
        self._block = (EXTENT_BLOCK, 1, 1)

    def execute(self, d_gpu: cp.ndarray, didx: np.ndarray, bidx: np.ndarray, gidx: np.ndarray,
                threshold: float, max_extent: int) -> tuple[np.ndarray, np.ndarray]:
        """Measure lower and upper channel extents for all hits on the GPU.

        Args:
            d_gpu (cp.ndarray): Dedoppler array, shape ``(D, B, F)``, float32.
            didx (np.ndarray): Drift-trial index per hit, shape ``(N,)``.
            bidx (np.ndarray): Beam index per hit, shape ``(N,)``.
            gidx (np.ndarray): Local channel index per hit, shape ``(N,)``.
            threshold (float): S/N level that defines the signal edge.
            max_extent (int): Maximum number of channels to scan on each side.

        Returns:
            tuple[np.ndarray, np.ndarray]: int32 ``(edge_l, edge_u)`` per hit.

        Raises:
            RuntimeError: If any hit's peak value is below ``threshold`` or NaN.
        """
        n_hits = len(didx)
        if n_hits == 0:
            return np.zeros(0, dtype='int32'), np.zeros(0, dtype='int32')
        if self.N_hits is None or not self.workspace or n_hits > self.N_hits:
            self.init(n_hits)

        d_gpu = cp.ascontiguousarray(d_gpu, dtype=cp.float32)
        D, B, F = d_gpu.shape
        ws = self.workspace
        didx_g = ws['didx'][:n_hits]
        bidx_g = ws['bidx'][:n_hits]
        gidx_g = ws['gidx'][:n_hits]
        edge_l_g = ws['edge_l'][:n_hits]
        edge_u_g = ws['edge_u'][:n_hits]

        didx_g[...] = cp.asarray(didx, dtype=cp.int32)
        bidx_g[...] = cp.asarray(bidx, dtype=cp.int32)
        gidx_g[...] = cp.asarray(gidx, dtype=cp.int32)

        peak_vals = d_gpu[didx_g, bidx_g, gidx_g]
        if bool((~(peak_vals >= threshold)).any()):
            raise RuntimeError("Signal < threshold. Check indexing is correct")

        grid = (ceil_div(n_hits, EXTENT_BLOCK), 1, 1)
        signal_extent_kernel(
            grid, (EXTENT_BLOCK, 1, 1),
            (d_gpu, didx_g, bidx_g, gidx_g, edge_l_g, edge_u_g,
             np.int32(D), np.int32(B), np.int32(F),
             np.float32(threshold), np.int32(max_extent), np.int32(n_hits)),
        )
        return cp.asnumpy(edge_l_g), cp.asnumpy(edge_u_g)
