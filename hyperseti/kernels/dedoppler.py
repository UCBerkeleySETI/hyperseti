import cupy as cp
import numpy as np

from .kernel_manager import KernelManager
from ..log import get_logger
from ..filter import apply_boxcar
from ..data_array import DataArray

logger = get_logger('hyperseti.dedoppler')

# Threads per block along the frequency axis
DEDOPP_BLOCK = 256
# CUDA limit on gridDim.y / gridDim.z
MAX_GRID_YZ = 65535

# Shared CUDA source for the three dedoppler kernels.
#
# Data layout:  data   (T, B, F) float32, C-contiguous
#               dedopp (D, B, F) float32, C-contiguous
# Grid layout:  x -> frequency channel (one thread per channel, guarded by f < F)
#               y -> dedoppler trial (grid-stride loop, so D may exceed 65535)
#               z -> beam
#
# The drift path for trial d starts at channel f and is offset by
# trunc(shift[d] * t / T) channels at timestep t. Samples that fall outside
# [0, F) are skipped, so a path never wraps into a neighbouring spectrum
# (issue #86). The per-timestep offset is updated incrementally (Bresenham
# style) so there is no integer division inside the time loop.
_DEDOPP_SRC = r'''
extern "C" __global__
void {name}(const float* __restrict__ data,
            float* __restrict__ out_a,
            float* __restrict__ out_b,
            const int* __restrict__ shift,
            const int F, const int T, const int B, const int D,
            const float sk_scale)
{{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;   // frequency channel
    const int b = blockIdx.z;                              // beam
    if (f >= F) return;                                    // remainder guard

    // Stride between successive timesteps of the same beam, and this beam's base offset
    const long long t_stride = (long long)B * F;
    const float* __restrict__ d_beam = data + (long long)b * F;

    for (int d = blockIdx.y; d < D; d += gridDim.y) {{
        const int s   = shift[d];
        const int sgn = (s < 0) ? -1 : 1;
        const int as  = (s < 0) ? -s : s;
        // |s| * t / T == q_step * t + (r_step * t) / T, tracked without division
        const int q_step = as / T;
        const int r_step = as % T;
        int q = 0;          // trunc(|s| * t / T)
        int r = 0;          // (|s| * t) mod T

        float S1 = 0.0f;
        float S2 = 0.0f;
        for (int t = 0; t < T; t++) {{
            const int chan = f + sgn * q;                  // C division truncates toward zero
            if (chan >= 0 && chan < F) {{
                const float v = d_beam[t * t_stride + chan];
                S1 += v;
                {accum_s2}
            }}
            // advance offset to timestep t+1
            q += q_step;
            r += r_step;
            if (r >= T) {{ r -= T; q += 1; }}
        }}

        const long long o = ((long long)d * B + b) * F + f;
        {store}
    }}
}}
'''

# Sum along path, normalised by sqrt(T) so S/N matches the input
_STORE_DD   = 'out_a[o] = S1 * rsqrtf((float)T);'
# Spectral kurtosis along path. sk_scale = (N_acc*T + 1) / (T - 1), computed in
# float on the host (the old kernel used integer division here).
_STORE_SK   = 'out_a[o] = sk_scale * ((float)T * (S2 / (S1 * S1)) - 1.0f);'
_STORE_DDSK = ('out_a[o] = S1 * rsqrtf((float)T);\n'
               '        out_b[o] = sk_scale * ((float)T * (S2 / (S1 * S1)) - 1.0f);')

dedoppler_kernel = cp.RawKernel(
    _DEDOPP_SRC.format(name='dedopplerKernel', accum_s2='', store=_STORE_DD),
    'dedopplerKernel')

dedoppler_kurtosis_kernel = cp.RawKernel(
    _DEDOPP_SRC.format(name='dedopplerKurtosisKernel', accum_s2='S2 += v * v;', store=_STORE_SK),
    'dedopplerKurtosisKernel')

dedoppler_with_kurtosis_kernel = cp.RawKernel(
    _DEDOPP_SRC.format(name='dedopplerWithKurtosisKernel', accum_s2='S2 += v * v;', store=_STORE_DDSK),
    'dedopplerWithKurtosisKernel')

_KERNELS = {'dedoppler': dedoppler_kernel,
            'kurtosis':  dedoppler_kurtosis_kernel,
            'ddsk':      dedoppler_with_kurtosis_kernel}


class DedopplerMan(KernelManager):
    """ Kernel manager for brute-force dedoppler kernels """
    def __init__(self):
        super().__init__('DedopplerMan')
        self.N_time  = None
        self.N_chan  = None
        self.N_beam  = None
        self.N_dopp  = None
        self.kernel  = None

    def init(self, N_time: int, N_beam: int, N_chan: int, N_dopp: int, kernel='dedoppler'):
        """ Initialize (or reinitialize) kernel

        Args:
            N_time (int): Number of timesteps in input data
            N_beam (int): Number of beams in input data
            N_chan (int): Number of frequency channels
            N_dopp (int): Number of dedoppler trials
            kernel (str): One of 'dedoppler', 'kurtosis' or 'ddsk'
        """
        if kernel not in _KERNELS:
            logger.critical("dedoppler: Unknown kernel={} !!".format(kernel))
            raise RuntimeError("Dedoppler failed, unknown kernel!")
        if N_beam > MAX_GRID_YZ:
            raise RuntimeError(f"DedopplerMan: N_beam={N_beam} exceeds CUDA grid limit ({MAX_GRID_YZ})")

        reinit = False
        if N_time != self.N_time: reinit = True
        if N_chan != self.N_chan: reinit = True
        if N_beam != self.N_beam: reinit = True
        if N_dopp != self.N_dopp: reinit = True
        if kernel != self.kernel: reinit = True

        if reinit:
            logger.debug(f'DedopplerMan: Reinitializing')
            self.N_time = N_time
            self.N_chan = N_chan
            self.N_beam = N_beam
            self.N_dopp = N_dopp
            self.kernel = kernel

            # Allocate GPU memory for dedoppler output. Kernels write every element,
            # so cp.empty is sufficient (no need to zero-fill).
            self.workspace = {}
            self.workspace['dedopp'] = cp.empty((N_dopp, N_beam, N_chan), dtype=cp.float32)
            if self.kernel == 'ddsk':
                self.workspace['dedopp_sk'] = cp.empty((N_dopp, N_beam, N_chan), dtype=cp.float32)

            # Grid: ceil(F / block) along frequency, trials along y (grid-stride if > limit), beams along z
            F_grid = (N_chan + DEDOPP_BLOCK - 1) // DEDOPP_BLOCK
            self._grid  = (int(F_grid), int(min(N_dopp, MAX_GRID_YZ)), int(N_beam))
            self._block = (DEDOPP_BLOCK,)

    def execute(self, data_array: DataArray, dd_shifts_gpu: cp.ndarray, boxcar_size: int=1) -> DataArray:
        """ Execute kernel to compute dedoppler array

        Args:
            data_array (DataArray): Input data, shape (N_time, N_beam, N_chan)
            dd_shifts_gpu (cp.ndarray): Total channel shift at t=T for each trial, int32, length N_dopp
            boxcar_size (int): Width of frequency boxcar to apply before dedoppler (1 = none)

        Returns:
            dedopp (cp.ndarray): (N_dopp, N_beam, N_chan) array; plus dedopp_sk if kernel == 'ddsk'.
                                 These are workspace buffers, overwritten on the next call.
        """
        ws = self.workspace
        # Calculate number of integrations within each (time-averaged) channel
        samps_per_sec = np.abs((1.0 / data_array.frequency.step).to('s').value) / 2 # Nyq sample rate for channel
        N_acc = int(data_array.time.step.to('s').value / samps_per_sec)

        # Kernels index a dense (T, B, F) float32 buffer by raw pointer. This is a no-op for
        # float32 C-contiguous cupy data; otherwise (e.g. uint8/uint16 filterbank data,
        # numpy input, or a strided view) it makes one contiguous float32 copy.
        d_gpu = cp.ascontiguousarray(cp.asarray(data_array.data), dtype=cp.float32)
        if d_gpu.shape != (self.N_time, self.N_beam, self.N_chan):
            raise RuntimeError(f"DedopplerMan: data shape {d_gpu.shape} does not match init() "
                               f"({self.N_time}, {self.N_beam}, {self.N_chan})")

        # Apply boxcar filter along frequency (axis 2), all beams at once
        if boxcar_size > 1:
            d_gpu = apply_boxcar(d_gpu, boxcar_size=boxcar_size, axis=2, mode='gaussian')

        shifts = cp.ascontiguousarray(dd_shifts_gpu, dtype=cp.int32)
        if shifts.size != self.N_dopp:
            raise RuntimeError(f"DedopplerMan: got {shifts.size} shifts, expected {self.N_dopp}")

        # SK prefactor, computed in floating point. T == 1 has no defined SK.
        T = self.N_time
        sk_scale = (N_acc * T + 1.0) / (T - 1.0) if T > 1 else np.nan
        if self.kernel in ('kurtosis', 'ddsk'):
            logger.debug(f'dedoppler {self.kernel}: rescaling SK by N_acc={N_acc}')

        out_a = ws['dedopp']
        out_b = ws['dedopp_sk'] if self.kernel == 'ddsk' else ws['dedopp']   # out_b unused unless ddsk
        _KERNELS[self.kernel](self._grid, self._block,
                              (d_gpu, out_a, out_b, shifts,
                               np.int32(self.N_chan), np.int32(T), np.int32(self.N_beam),
                               np.int32(self.N_dopp), np.float32(sk_scale)))

        if self.kernel == 'ddsk':
            return ws['dedopp'], ws['dedopp_sk']
        else:
            return ws['dedopp']
