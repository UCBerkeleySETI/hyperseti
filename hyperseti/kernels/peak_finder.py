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

    // Accumulate in registers; strict '>' keeps the first index on ties (matches argmax)
    float best = d[0];
    int   best_t = 0;
    for (int t = 1; t < T; t++) {
        const float v = d[t * t_stride];
        if (v > best) {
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
        if (v > best) {
            best = v;
            best_f = idx;
        }
    }
    maxval_k[tid] = best;
    maxidx_f[tid] = best_f;
    maxidx_t[tid] = maxidx_in[best_f];
}
''', 'maxReduceKernel')


def _as_3d(d_gpu: cp.ndarray) -> cp.ndarray:
    """ Return a C-contiguous float32 (T, B, F) view of a 2D (T, F) or 3D (T, B, F) array

    No copy is made for float32 C-contiguous cupy input.
    """
    d_gpu = cp.ascontiguousarray(cp.asarray(d_gpu), dtype=cp.float32)
    if d_gpu.ndim == 2:
        d_gpu = d_gpu[:, None, :]
    if d_gpu.ndim != 3:
        raise RuntimeError(f"Peak finder expects a 2D (T, F) or 3D (T, B, F) array, got shape {d_gpu.shape}")
    return d_gpu


def find_max_1D(d_gpu: cp.ndarray, maxval_gpu: cp.ndarray, maxidx_gpu: cp.ndarray, beam_id: int=0):
    """ Run maxKernel -- finds maximum along slow-varying (outer) axis

    Used by PeakFinder class, along with find_max_reduce second-stage search.

    Args:
        d_gpu (cp.ndarray): 2D (time, frequency) or 3D (time, beam, frequency) array to search
        maxval_gpu (cp.ndarray): Max values found along slow-varying axis (e.g. time axis)
        maxidx_gpu (cp.ndarray): Corresponding index on slow-varying axis where max was found
        beam_id (int): Beam to search, for 3D input
    """
    d3 = _as_3d(d_gpu)
    N_time, N_beam, N_chan = d3.shape
    F_grid = (N_chan + PEAK_BLOCK - 1) // PEAK_BLOCK
    max_kernel((F_grid,), (PEAK_BLOCK,),
               (d3, maxval_gpu, maxidx_gpu, np.int32(N_chan), np.int32(N_time),
                np.int32(N_beam), np.int32(beam_id)))


def find_max_reduce(maxval_gpu: cp.ndarray, maxidx_gpu: cp.ndarray, maxval_k_gpu: cp.ndarray,
                    maxidx_f_gpu: cp.ndarray, maxidx_t_gpu: cp.ndarray, K: int):
    """ Run maxReduceKernel -- finds maximum for 1D array within blocked search kernel of size K

    Designed to process output of find_max_1D to do secondary search within blocks of size (N_time, K)

    Args:
        maxval_gpu (cp.ndarray): Max values output from find_max_1D
        maxidx_gpu (cp.ndarray): Max indexes output from find_max_1D
        maxval_k_gpu (cp.ndarray): Array with ceil(N_chan / K) elements, local maxima within block
        maxidx_f_gpu (cp.ndarray): Array with ceil(N_chan / K) elements, index of max within search block (e.g. frequency)
        maxidx_t_gpu (cp.ndarray): Array with ceil(N_chan / K) elements, index of slowly-varying axis (e.g. time)
    """
    N_chan = maxval_gpu.shape[0]
    N_out  = (N_chan + K - 1) // K
    grid   = (N_out + PEAK_BLOCK - 1) // PEAK_BLOCK
    max_reduce_kernel((grid,), (PEAK_BLOCK,),
                      (maxval_gpu, maxidx_gpu, maxval_k_gpu, maxidx_f_gpu, maxidx_t_gpu,
                       np.int32(N_chan), np.int32(K)))


class PeakFinderMan(KernelManager):
    """ Finds peaks in 2D arrays

    Divides array up along fast-varying axis into blocks of size K,
    then searches each block for the maximum value within the block.
    The search is done in two stages:
        1. Find maximum along the slow-varying axis (reduction by N_time)
        2. Find maximum in reduced array within search block of size K

    The output is a list of maximum values and corresponding indexes, which
    is sorted by increasing frequency channel.

    Provides the following methods:
        pf.init()    - initialize/allocate memory
        pf.execute() - execute peak search

    Notes:
        N_chan need not be a multiple of K: the final block is partial.
    """
    def __init__(self):
        super().__init__('PeakFinder')
        self.K = None
        self.N_chan = None
        self.N_time = None

    def init(self, N_chan: int, N_time: int, K: int):
        """ Initialize peak finder (allocate memory)

        Args:
            N_chan (int): Number of channels in data array
            N_time (int): Number of time integrations
            K (int): Kernel search size
        """
        K = max(int(K), 1)
        if (N_chan, N_time, K) == (self.N_chan, self.N_time, self.K):
            return      # Already allocated with these dimensions

        self.K = K
        self.N_chan = N_chan
        self.N_time = N_time
        N_out = (N_chan + K - 1) // K

        # Allocate on GPU. Kernels write every element, so no zero-fill needed.
        self.workspace = {}
        self.workspace['maxval_gpu']   = cp.empty(N_chan, dtype='float32')
        self.workspace['maxidx_gpu']   = cp.empty(N_chan, dtype='int32')
        self.workspace['maxval_k_gpu'] = cp.empty(N_out, dtype='float32')
        self.workspace['maxidx_f_gpu'] = cp.empty(N_out, dtype='int32')
        self.workspace['maxidx_t_gpu'] = cp.empty(N_out, dtype='int32')

    def execute(self, d_gpu: cp.ndarray, beam_id: int=0):
        """ Execute peak finder

        Args:
            d_gpu (cp.ndarray): 2D (N_time, N_chan) or 3D (N_time, N_beam, N_chan) array
            beam_id (int): Beam to search (3D input only)
        """
        d3 = _as_3d(d_gpu)
        if (d3.shape[0], d3.shape[2]) != (self.N_time, self.N_chan):
            raise RuntimeError(f"Array dimensions {d_gpu.shape} do not match those passed during init() ({self.N_time}, {self.N_chan})")
        if not 0 <= beam_id < d3.shape[1]:
            raise RuntimeError(f"beam_id={beam_id} out of range for array with {d3.shape[1]} beams")

        ws = self.workspace
        find_max_1D(d3, ws['maxval_gpu'], ws['maxidx_gpu'], beam_id=beam_id)
        find_max_reduce(ws['maxval_gpu'], ws['maxidx_gpu'], ws['maxval_k_gpu'],
                        ws['maxidx_f_gpu'], ws['maxidx_t_gpu'], self.K)

        return ws['maxval_k_gpu'], ws['maxidx_f_gpu'], ws['maxidx_t_gpu']

    def find_peaks(self, d_gpu: cp.ndarray, return_space: str='cpu', beam_id: int=0):
        """ Find peaks in data

        Args:
            d_gpu (cp.ndarray): 2D (N_time, N_chan) or 3D (N_time, N_beam, N_chan) data array to search
        """
        ws = self.workspace
        self.execute(d_gpu, beam_id=beam_id)
        if return_space != 'cpu':
            return ws['maxval_k_gpu'], ws['maxidx_f_gpu'], ws['maxidx_t_gpu']
        else:
            return cp.asnumpy(ws['maxval_k_gpu']), cp.asnumpy(ws['maxidx_f_gpu']), cp.asnumpy(ws['maxidx_t_gpu'])

    def hitsearch(self, d_arr: cp.ndarray, threshold: float, min_spacing: float, beam_id: int=0, return_space: str='cpu'):
        """ Find peaks in data above threshold

        Also applies a third-stage filter to ensure hits have a minimum spacing

        Args:
            d_arr (cp.ndarray): (time, beam, freq) data array to search; the beam is
                                selected inside the kernel, so no copy is made.
        """
        self.execute(d_arr, beam_id=beam_id)

        mask  = self.workspace['maxval_k_gpu'] > threshold
        hits  = cp.asnumpy(self.workspace['maxval_k_gpu'][mask])
        idx_f = cp.asnumpy(self.workspace['maxidx_f_gpu'][mask])
        idx_t = cp.asnumpy(self.workspace['maxidx_t_gpu'][mask])

        if len(hits) < 1:
            return hits, idx_f, idx_t       # return empty lists
        else:
            df = np.column_stack((np.arange(len(hits)), hits, idx_f, idx_t))
            df = _group_hits(df, min_spacing)
            return df[:, 1], df[:, 2].astype('int32'), df[:, 3].astype('int32')

def _group_hits(df, min_spacing):
    """ Helper function to sort list of hits into groups

    # Final stage of hitsearch: we need to make sure only one maxima within
    # The minimum spacing. We loop through and assign to groups
    # Then find the maximum for each group.
    """
    if len(df) == 0:
        return df

    # Group by frequency spacing
    group_ids = (np.diff(df[:, 2], prepend=df[0, 2] - min_spacing) >= min_spacing).cumsum()

    # Sort by group ID and value (descending) to get max first in each group
    sort_order = np.lexsort((-df[:, 1], group_ids))
    sorted_groups = group_ids[sort_order]

    # Find first occurrence of each group (which is the max due to sorting)
    _, first_indices = np.unique(sorted_groups, return_index=True)

    # Map back to original indices
    result_indices = sort_order[first_indices]

    # Sort results by original frequency order
    result_indices = result_indices[np.argsort(df[result_indices, 2])]

    return df[result_indices]

def peak_find(dedopp_data: cp.ndarray, threshold: float, min_spacing: float, beam_id: int=0, mm: PeakFinderMan=None):
        """ Find peaks in data above threshold

        Also applies a third-stage filter to ensure hits have a minimum spacing

        Args:
            dedopp_data (cp.ndarray): (dedopp, beam, freq) data array to search
        """
        K = 2**(int(np.log2(max(min_spacing, 1))))
        N_chan=dedopp_data.shape[2]
        N_beam=dedopp_data.shape[1]
        N_time=dedopp_data.shape[0]

        if isinstance(mm, PeakFinderMan):
            pf = mm
        else:
            pf = PeakFinderMan()
        pf.init(N_chan=N_chan, N_time=N_time, K=K)
        maxval_gpu, maxidx_f_gpu, maxidx_t_gpu = pf.hitsearch(dedopp_data, threshold, min_spacing, beam_id=beam_id)
        return maxval_gpu, maxidx_f_gpu, maxidx_t_gpu
