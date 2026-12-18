from __future__ import annotations

import bisect
import numpy as np
import cupy as cp

from .kernel_manager import KernelManager

# Threads per block for peak-finder kernels
PEAK_BLOCK = 256

# Stage 1: max along the slow-varying (outer, e.g. drift-rate) axis for every channel.
# Data layout is (T, B, F); one beam (b) is searched per launch, so no copy of the
# beam slice is needed. Grid is ceil(F / block), guarded by f < F.
max_kernel = cp.RawKernel(r'''
extern "C" __global__
void maxKernel(const float* __restrict__ data, float* __restrict__ maxval,
               int* __restrict__ maxidx, const int F, const int T, const int B, const int b)
{
    /* Each thread finds the maximum over T for one frequency channel

     F: N_frequency channels
     T: N_timesteps (or N_dedoppler trials)
     B: N_beams in data array
     b: beam index to search

     * maxval:  Peak values array (length F)
     * maxidx:  Peak T index array (length F)
    */
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;

    const long long t_stride = (long long)B * F;
    const float* __restrict__ d = data + (long long)b * F + f;

    // Accumulate in registers; strict '>' keeps the first index on ties (matches argmax).
    // If d[0] is NaN, recover on the first non-NaN sample so NaN never masks valid peaks.
    float best = d[0];
    int   best_t = 0;
    for (int t = 1; t < T; t++) {
        const float v = d[t * t_stride];
        if ((isnan(best) && !isnan(v)) || v > best) {
            best = v;
            best_t = t;
        }
    }
    maxval[f] = best;
    maxidx[f] = best_t;
}
''', 'maxKernel')

# Stage 2: max within each block of K channels. N_out = ceil(F / K); the last
# block may be partial, so every read is guarded by idx < F.
max_reduce_kernel = cp.RawKernel(r'''
extern "C" __global__
void maxReduceKernel(const float* __restrict__ maxval_in, const int* __restrict__ maxidx_in,
                     float* __restrict__ maxval_k, int* __restrict__ maxidx_f,
                     int* __restrict__ maxidx_t, const int F, const int K)
{
    /* Each thread finds maxidx and maxval within kernel search footprint

     F: N_frequency channels
     K: search kernel size

     * maxval_k:  Peak values array
     * maxidx_f:  Peak F index array
     * maxidx_t:  Peak T index array
    */
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long start = (long long)K * tid;
    if (start >= F) return;

    const int stop = (int)min((long long)F, start + K);
    float best   = maxval_in[start];
    int   best_f = (int)start;
    for (int idx = (int)start + 1; idx < stop; idx++) {
        const float v = maxval_in[idx];
        if ((isnan(best) && !isnan(v)) || v > best) {
            best = v;
            best_f = idx;
        }
    }
    maxval_k[tid] = best;
    maxidx_f[tid] = best_f;
    maxidx_t[tid] = maxidx_in[best_f];
}
''', 'maxReduceKernel')

# Stage 3: Single-pass local-window non-maximum suppression over sorted candidate hits.
# Each thread scans all sorted neighbours within +/- min_spacing (stopping early once
# |f_j - f_i| >= min_spacing), guaranteeing no two surviving hits are closer than min_spacing.
filter_adjacent_kernel = cp.RawKernel(r'''
extern "C" __global__
void filterAdjacentKernel(const float* __restrict__ maxval_k,
                          const int* __restrict__ maxidx_f,
                          bool* __restrict__ keep_mask,
                          const int N, const float min_spacing)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    const float my_val = maxval_k[tid];
    const int my_f = maxidx_f[tid];
    bool keep = !isnan(my_val);

    // Suppress if any earlier hit within min_spacing is stronger or tied (leftmost wins ties)
    for (int j = tid - 1; j >= 0 && keep; j--) {
        if ((float)(my_f - maxidx_f[j]) >= min_spacing) break;
        if (maxval_k[j] >= my_val) {
            keep = false;
        }
    }

    // Suppress if any later hit within min_spacing is strictly stronger
    for (int j = tid + 1; j < N && keep; j++) {
        if ((float)(maxidx_f[j] - my_f) >= min_spacing) break;
        if (maxval_k[j] > my_val) {
            keep = false;
        }
    }

    keep_mask[tid] = keep;
}
''', 'filterAdjacentKernel')


def _as_3d(d_gpu: cp.ndarray) -> cp.ndarray:
    """Return a C-contiguous float32 (T, B, F) view of a 2D (T, F) or 3D (T, B, F) array.

    No copy is made for float32 C-contiguous cupy input.
    """
    d_gpu = cp.ascontiguousarray(cp.asarray(d_gpu), dtype=cp.float32)
    if d_gpu.ndim == 2:
        d_gpu = d_gpu[:, None, :]
    if d_gpu.ndim != 3:
        raise RuntimeError(f"Peak finder expects a 2D (T, F) or 3D (T, B, F) array, got shape {d_gpu.shape}")
    return d_gpu


def find_max_1D(d_gpu: cp.ndarray, maxval_gpu: cp.ndarray, maxidx_gpu: cp.ndarray,
                beam_id: int = 0) -> None:
    """Run maxKernel -- finds maximum along slow-varying (outer) axis.

    NaN values never win over a finite value; ties keep the first (smallest) index.

    Args:
        d_gpu (cp.ndarray): Data, shape (N_time, N_chan) or (N_time, N_beam, N_chan);
            cast to contiguous float32.
        maxval_gpu (cp.ndarray): Output, float32, shape (N_chan,): maximum over the
            outer axis for each channel. Written in place.
        maxidx_gpu (cp.ndarray): Output, int32, shape (N_chan,): outer-axis index of
            each maximum. Written in place.
        beam_id (int): Beam index to search.
    """
    d3 = _as_3d(d_gpu)
    N_time, N_beam, N_chan = d3.shape
    F_grid = (N_chan + PEAK_BLOCK - 1) // PEAK_BLOCK
    max_kernel((F_grid,), (PEAK_BLOCK,),
               (d3, maxval_gpu, maxidx_gpu, np.int32(N_chan), np.int32(N_time),
                np.int32(N_beam), np.int32(beam_id)))


def find_max_reduce(maxval_gpu: cp.ndarray, maxidx_gpu: cp.ndarray, maxval_k_gpu: cp.ndarray,
                    maxidx_f_gpu: cp.ndarray, maxidx_t_gpu: cp.ndarray, K: int) -> None:
    """Run maxReduceKernel -- finds maximum for 1D array within blocked search kernel of size K.

    The channel axis is split into N_out = ceil(N_chan / K) blocks of K channels (the
    last block may be partial) and the maximum of each block is kept.

    Args:
        maxval_gpu (cp.ndarray): Per-channel maxima from ``find_max_1D``, float32,
            shape (N_chan,).
        maxidx_gpu (cp.ndarray): Per-channel outer-axis indexes from ``find_max_1D``,
            int32, shape (N_chan,).
        maxval_k_gpu (cp.ndarray): Output, float32, shape (N_out,): block maxima.
        maxidx_f_gpu (cp.ndarray): Output, int32, shape (N_out,): channel index of
            each block maximum.
        maxidx_t_gpu (cp.ndarray): Output, int32, shape (N_out,): outer-axis index of
            each block maximum.
        K (int): Block size in channels.
    """
    N_chan = maxval_gpu.shape[0]
    N_out = (N_chan + K - 1) // K
    grid = (N_out + PEAK_BLOCK - 1) // PEAK_BLOCK
    max_reduce_kernel((grid,), (PEAK_BLOCK,),
                      (maxval_gpu, maxidx_gpu, maxval_k_gpu, maxidx_f_gpu, maxidx_t_gpu,
                       np.int32(N_chan), np.int32(K)))


def filter_adjacent_hits(maxval_k_gpu: cp.ndarray, maxidx_f_gpu: cp.ndarray,
                         maxidx_t_gpu: cp.ndarray, min_spacing: float,
                         keep_mask: cp.ndarray | None = None
                         ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Filter adjacent hits that violate min_spacing requirement using exact greedy NMS.

    Candidates are visited in descending SNR order (ties broken toward smaller
    frequency index), so no suppressed peak can falsely suppress a weaker peak
    outside the true winner's exclusion window. The suppression runs on the CPU
    (candidates are copied to host); NaN candidates are always dropped.

    Args:
        maxval_k_gpu (cp.ndarray): Candidate peak values, float32, shape (N,).
        maxidx_f_gpu (cp.ndarray): Candidate channel indexes, int32, shape (N,).
        maxidx_t_gpu (cp.ndarray): Candidate outer-axis (drift) indexes, int32, shape (N,).
        min_spacing (float): Minimum separation between kept hits, in channels.
            Values <= 0 disable suppression.
        keep_mask (cp.ndarray): Optional bool scratch buffer of at least N elements to
            reuse; a new one is allocated if ``None`` or too small.

    Returns:
        (cp.ndarray, cp.ndarray, cp.ndarray): Kept values, channel indexes and
        outer-axis indexes, in their original (channel) order.
    """
    N = len(maxval_k_gpu)
    if N == 0:
        return maxval_k_gpu, maxidx_f_gpu, maxidx_t_gpu

    vals = cp.asnumpy(maxval_k_gpu)
    f_arr = cp.asnumpy(maxidx_f_gpu)
    min_sp = float(min_spacing)

    # Sort descending by value, ascending by frequency index for deterministic tie-breaking
    safe_vals = np.where(np.isnan(vals), -np.inf, vals)
    order = np.lexsort((f_arr, -safe_vals))

    keep_np = np.zeros(N, dtype=bool)
    kept_f = []
    for idx in order:
        if np.isnan(vals[idx]):
            continue
        f = int(f_arr[idx])
        if min_sp > 0:
            pos = bisect.bisect_left(kept_f, f)
            if pos > 0 and (f - kept_f[pos - 1]) < min_sp:
                continue
            if pos < len(kept_f) and (kept_f[pos] - f) < min_sp:
                continue
        keep_np[idx] = True
        bisect.insort(kept_f, f)

    if keep_mask is None or keep_mask.size < N:
        keep_buf = cp.asarray(keep_np, dtype=cp.bool_)
    else:
        keep_buf = keep_mask[:N]
        keep_buf[...] = cp.asarray(keep_np, dtype=cp.bool_)

    return maxval_k_gpu[keep_buf], maxidx_f_gpu[keep_buf], maxidx_t_gpu[keep_buf]


class PeakFinderMan(KernelManager):
    """Finds peaks in 2D arrays.

    Divides array up along fast-varying axis into blocks of size K,
    then searches each block for the maximum value within the block.
    The search is done in two stages:

    1. Find maximum along the slow-varying axis (reduction by N_time)
    2. Find maximum in reduced array within search block of size K

    ``hitsearch()`` then applies a threshold and min_spacing suppression.
    """

    def __init__(self) -> None:
        """Create the manager; dimensions are set by the first ``init()`` call."""
        super().__init__('PeakFinder')
        self.K = None
        self.N_chan = None
        self.N_time = None

    def init(self, N_chan: int, N_time: int, K: int) -> None:
        """Initialize peak finder (allocate workspace memory).

        Allocates per-channel buffers of shape (N_chan,) (``maxval_gpu`` float32,
        ``maxidx_gpu`` int32) and per-block buffers of shape (ceil(N_chan / K),)
        (``maxval_k_gpu`` float32, ``maxidx_f_gpu`` / ``maxidx_t_gpu`` int32,
        ``keep_mask_gpu`` bool). Calling again with the same arguments is a no-op.

        Args:
            N_chan (int): Number of frequency channels (fast axis).
            N_time (int): Length of the outer axis (time steps or drift trials); only
                used to check the shape passed to ``execute()``.
            K (int): Search block size in channels (values below 1 are treated as 1).
        """
        K = max(int(K), 1)
        if (N_chan, N_time, K) == (self.N_chan, self.N_time, self.K):
            return

        self.K = K
        self.N_chan = N_chan
        self.N_time = N_time
        N_out = (N_chan + K - 1) // K

        self.workspace.clear()
        self.workspace['maxval_gpu'] = cp.empty(N_chan, dtype='float32')
        self.workspace['maxidx_gpu'] = cp.empty(N_chan, dtype='int32')
        self.workspace['maxval_k_gpu'] = cp.empty(N_out, dtype='float32')
        self.workspace['maxidx_f_gpu'] = cp.empty(N_out, dtype='int32')
        self.workspace['maxidx_t_gpu'] = cp.empty(N_out, dtype='int32')
        self.workspace['keep_mask_gpu'] = cp.empty(N_out, dtype=cp.bool_)

        self._grid = (int((N_chan + PEAK_BLOCK - 1) // PEAK_BLOCK),)
        self._block = (PEAK_BLOCK,)

    def execute(self, d_gpu: cp.ndarray, beam_id: int = 0
                ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Execute peak finder: block maxima of one beam, without thresholding.

        Args:
            d_gpu (cp.ndarray): Data, shape (N_time, N_chan) or (N_time, N_beam, N_chan);
                cast to contiguous float32.
            beam_id (int): Beam index to search.

        Returns:
            (cp.ndarray, cp.ndarray, cp.ndarray): Workspace buffers of shape
            (ceil(N_chan / K),): peak value (float32), channel index (int32) and
            outer-axis index (int32) of each block. Reused by the next call.

        Raises:
            RuntimeError: If the array shape does not match ``init()`` or ``beam_id``
                is out of range.
        """
        d3 = _as_3d(d_gpu)
        if (d3.shape[0], d3.shape[2]) != (self.N_time, self.N_chan):
            raise RuntimeError(
                f"Array dimensions {d_gpu.shape} do not match those passed during init() ({self.N_time}, {self.N_chan})"
            )
        if not 0 <= beam_id < d3.shape[1]:
            raise RuntimeError(f"beam_id={beam_id} out of range for array with {d3.shape[1]} beams")

        ws = self.workspace
        find_max_1D(d3, ws['maxval_gpu'], ws['maxidx_gpu'], beam_id=beam_id)
        find_max_reduce(ws['maxval_gpu'], ws['maxidx_gpu'], ws['maxval_k_gpu'],
                        ws['maxidx_f_gpu'], ws['maxidx_t_gpu'], self.K)

        return ws['maxval_k_gpu'], ws['maxidx_f_gpu'], ws['maxidx_t_gpu']

    def find_peaks(self, d_gpu: cp.ndarray, return_space: str = 'cpu', beam_id: int = 0
                   ) -> tuple[np.ndarray | cp.ndarray, np.ndarray | cp.ndarray, np.ndarray | cp.ndarray]:
        """Find peaks in data (block maxima, no threshold or spacing filter).

        Args:
            d_gpu (cp.ndarray): Data, shape (N_time, N_chan) or (N_time, N_beam, N_chan).
            return_space (str): 'cpu' to return NumPy copies; anything else returns the
                CuPy workspace buffers.
            beam_id (int): Beam index to search.

        Returns:
            (array, array, array): Peak values, channel indexes and outer-axis indexes,
            as from ``execute()``.
        """
        ws = self.workspace
        self.execute(d_gpu, beam_id=beam_id)
        if return_space != 'cpu':
            return ws['maxval_k_gpu'], ws['maxidx_f_gpu'], ws['maxidx_t_gpu']
        return cp.asnumpy(ws['maxval_k_gpu']), cp.asnumpy(ws['maxidx_f_gpu']), cp.asnumpy(ws['maxidx_t_gpu'])

    def hitsearch(self, d_arr: cp.ndarray, threshold: float, min_spacing: float,
                  beam_id: int = 0, return_space: str = 'cpu'
                  ) -> tuple[np.ndarray | cp.ndarray, np.ndarray | cp.ndarray, np.ndarray | cp.ndarray]:
        """Find peaks in data above threshold with min_spacing suppression.

        Args:
            d_arr (cp.ndarray): Data, shape (N_time, N_chan) or (N_time, N_beam, N_chan),
                typically a dedoppler plane (drift, beam, frequency).
            threshold (float): Keep block maxima strictly greater than this value.
            min_spacing (float): Minimum separation between kept hits, in channels
                (see ``filter_adjacent_hits``).
            beam_id (int): Beam index to search.
            return_space (str): 'cpu' to return NumPy arrays; anything else returns
                CuPy arrays.

        Returns:
            (array, array, array): Peak values (float32), channel indexes (int32) and
            outer-axis indexes (int32) of the kept hits.
        """
        self.execute(d_arr, beam_id=beam_id)

        mask = self.workspace['maxval_k_gpu'] > threshold
        maxval_k_filtered = self.workspace['maxval_k_gpu'][mask]
        maxidx_f_filtered = self.workspace['maxidx_f_gpu'][mask]
        maxidx_t_filtered = self.workspace['maxidx_t_gpu'][mask]

        if len(maxval_k_filtered) < 1:
            if return_space == 'cpu':
                return cp.asnumpy(maxval_k_filtered), cp.asnumpy(maxidx_f_filtered), cp.asnumpy(maxidx_t_filtered)
            return maxval_k_filtered, maxidx_f_filtered, maxidx_t_filtered

        hits_gpu, idx_f_gpu, idx_t_gpu = filter_adjacent_hits(
            maxval_k_filtered, maxidx_f_filtered, maxidx_t_filtered,
            min_spacing, keep_mask=self.workspace.get('keep_mask_gpu'),
        )

        if return_space == 'cpu':
            return cp.asnumpy(hits_gpu), cp.asnumpy(idx_f_gpu), cp.asnumpy(idx_t_gpu)
        return hits_gpu, idx_f_gpu, idx_t_gpu


def peak_find(dedopp_data: cp.ndarray, threshold: float, min_spacing: float,
              beam_id: int = 0, mm: PeakFinderMan | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find peaks in data above threshold with min_spacing suppression.

    The search block size K is the largest power of two not above
    max(min_spacing, 1).

    Args:
        dedopp_data (cp.ndarray): Dedoppler data, shape (N_dopp, N_beam, N_chan).
        threshold (float): Keep peaks strictly greater than this value.
        min_spacing (float): Minimum separation between kept hits, in channels.
        beam_id (int): Beam index to search.
        mm (PeakFinderMan): Optional kernel manager to reuse; a new one is created if
            ``None``.

    Returns:
        (np.ndarray, np.ndarray, np.ndarray): Peak values, channel indexes and drift
        (outer-axis) indexes of the kept hits.
    """
    K = 2**(int(np.log2(max(min_spacing, 1))))
    N_chan = dedopp_data.shape[2]
    N_time = dedopp_data.shape[0]

    if isinstance(mm, PeakFinderMan):
        pf = mm
    else:
        pf = PeakFinderMan()
    pf.init(N_chan=N_chan, N_time=N_time, K=K)
    return pf.hitsearch(dedopp_data, threshold, min_spacing, beam_id=beam_id)
