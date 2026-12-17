import cupy as cp
import numpy as np

from .kernel_manager import KernelManager
from ..log import get_logger
from ..filter import apply_boxcar
from ..data_array import DataArray

logger = get_logger('hyperseti.dedoppler')

# Threads per block along the frequency axis
DEDOPP_BLOCK = 256
# Number of drift trials processed per thread per grid-stride iteration
D_TILE = 4
# CUDA limit on gridDim.y / gridDim.z
MAX_GRID_YZ = 65535

# Shared CUDA source for the three dedoppler kernels.
#
# Data layout:  data   (T, B, F) float32, C-contiguous
#               dedopp (D, B, F) float32, C-contiguous
# Grid layout:  x -> frequency channel (one thread per channel, guarded by f < F)
#               y -> dedoppler trial tiles of size D_TILE (grid-stride loop)
#               z -> beam
#
# The drift path for trial d starts at channel f and is offset by
# round(shift[d] * t / T) channels at timestep t (rounded half away from zero, so
# paths are symmetric in the sign of the shift). Rounding, not truncation: with
# truncation the offset trails the drift line by up to a channel, and shifts of
# +-1 never move at all (trunc(t / T) = 0 for t < T), so they duplicate shift 0
# and a stationary tone is reported at drift +-delta_dd. Samples that fall outside
# [0, F) are skipped, so a path never wraps into a neighbouring spectrum
# (issue #86). Each thread reuses the t=0 sample across D_TILE trials and tracks
# n_valid so edge-truncated SK estimates remain unbiased and zero-division yields NaN.
_DEDOPP_SRC = r'''
extern "C" __global__
void {name}(const float* __restrict__ data,
            float* __restrict__ out_a,
            float* __restrict__ out_b,
            const int* __restrict__ shift,
            const int F, const int T, const int B, const int D,
            const float n_acc)
{{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;   // frequency channel
    const int b = blockIdx.z;                              // beam
    if (f >= F) return;                                    // remainder guard

    const long long t_stride = (long long)B * F;
    const float* __restrict__ d_beam = data + (long long)b * F;
    // At t = 0 every trial samples channel f, so load once and reuse across trials
    const float v0 = d_beam[f];
    const int d_stride = gridDim.y * 4;

    for (int d0 = blockIdx.y * 4; d0 < D; d0 += d_stride) {{
        const int n_rem = min(4, D - d0);
        int sgn[4], q_step[4], r_step[4], q[4], r[4], n_valid[4];
        float S1[4], S2[4];

        #pragma unroll
        for (int k = 0; k < 4; k++) {{
            if (k < n_rem) {{
                const int s = shift[d0 + k];
                sgn[k] = (s < 0) ? -1 : 1;
                const int as = (s < 0) ? -s : s;
                q_step[k] = as / T;
                r_step[k] = as % T;
                // Offset round(|s| * t / T) = floor((|s| * t + T/2) / T): q and r are the
                // quotient and remainder of (|s| * t + T/2) / T, here at t = 1
                q[k] = (as + T / 2) / T;
                r[k] = (as + T / 2) % T;
            }} else {{
                sgn[k] = 1;
                q_step[k] = 0;
                r_step[k] = 0;
                q[k] = 0;
                r[k] = 0;
            }}
            S1[k] = v0;
            S2[k] = v0 * v0;
            n_valid[k] = 1;
        }}

        for (int t = 1; t < T; t++) {{
            const float* __restrict__ d_t = d_beam + (long long)t * t_stride;
            #pragma unroll
            for (int k = 0; k < 4; k++) {{
                if (k < n_rem) {{
                    const int chan = f + sgn[k] * q[k];
                    if (chan >= 0 && chan < F) {{
                        const float v = d_t[chan];
                        S1[k] += v;
                        {accum_s2}
                        n_valid[k] += 1;
                    }}
                    q[k] += q_step[k];
                    r[k] += r_step[k];
                    if (r[k] >= T) {{ r[k] -= T; q[k] += 1; }}
                }}
            }}
        }}

        #pragma unroll
        for (int k = 0; k < 4; k++) {{
            if (k < n_rem) {{
                const long long o = ((long long)(d0 + k) * B + b) * F + f;
                {store}
            }}
        }}
    }}
}}
'''

# Sum along path, normalised by sqrt(T) so S/N matches the input
_STORE_DD = 'out_a[o] = S1[k] * rsqrtf((float)T);'
# Spectral kurtosis along path using actual n_valid samples, guarding S1 == 0 and n_valid <= 1
_STORE_SK = (
    'if (n_valid[k] > 1 && S1[k] != 0.0f) {\n'
    '                    const float fn = (float)n_valid[k];\n'
    '                    const float sk_scale = (n_acc * fn + 1.0f) / (fn - 1.0f);\n'
    '                    out_a[o] = sk_scale * (fn * (S2[k] / (S1[k] * S1[k])) - 1.0f);\n'
    '                } else {\n'
    '                    out_a[o] = nanf("");\n'
    '                }'
)
_STORE_DDSK = (
    'out_a[o] = S1[k] * rsqrtf((float)T);\n'
    '                if (n_valid[k] > 1 && S1[k] != 0.0f) {\n'
    '                    const float fn = (float)n_valid[k];\n'
    '                    const float sk_scale = (n_acc * fn + 1.0f) / (fn - 1.0f);\n'
    '                    out_b[o] = sk_scale * (fn * (S2[k] / (S1[k] * S1[k])) - 1.0f);\n'
    '                } else {\n'
    '                    out_b[o] = nanf("");\n'
    '                }'
)

dedoppler_kernel = cp.RawKernel(
    _DEDOPP_SRC.format(name='dedopplerKernel', accum_s2='', store=_STORE_DD),
    'dedopplerKernel')

dedoppler_kurtosis_kernel = cp.RawKernel(
    _DEDOPP_SRC.format(name='dedopplerKurtosisKernel', accum_s2='S2[k] += v * v;', store=_STORE_SK),
    'dedopplerKurtosisKernel')

dedoppler_with_kurtosis_kernel = cp.RawKernel(
    _DEDOPP_SRC.format(name='dedopplerWithKurtosisKernel', accum_s2='S2[k] += v * v;', store=_STORE_DDSK),
    'dedopplerWithKurtosisKernel')

_KERNELS = {'dedoppler': dedoppler_kernel,
            'kurtosis':  dedoppler_kurtosis_kernel,
            'ddsk':      dedoppler_with_kurtosis_kernel}


class DedopplerMan(KernelManager):
    """Kernel manager for brute-force dedoppler kernels."""

    def __init__(self):
        super().__init__('DedopplerMan')
        self.N_time = None
        self.N_chan = None
        self.N_beam = None
        self.N_dopp = None
        self.kernel = None

    def init(self, N_time: int, N_beam: int, N_chan: int, N_dopp: int, kernel='dedoppler'):
        """Initialize (or reinitialize) kernel.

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

        reinit = (
            N_time != self.N_time
            or N_chan != self.N_chan
            or N_beam != self.N_beam
            or N_dopp != self.N_dopp
            or kernel != self.kernel
        )

        if reinit:
            logger.debug('DedopplerMan: Reinitializing')
            self.N_time = N_time
            self.N_chan = N_chan
            self.N_beam = N_beam
            self.N_dopp = N_dopp
            self.kernel = kernel

            self.workspace.clear()
            self.workspace['dedopp'] = cp.empty((N_dopp, N_beam, N_chan), dtype=cp.float32)
            if self.kernel == 'ddsk':
                self.workspace['dedopp_sk'] = cp.empty((N_dopp, N_beam, N_chan), dtype=cp.float32)

            F_grid = (N_chan + DEDOPP_BLOCK - 1) // DEDOPP_BLOCK
            D_grid = min((N_dopp + D_TILE - 1) // D_TILE, MAX_GRID_YZ) if N_dopp > 0 else 1
            self._grid = (int(F_grid), int(D_grid), int(N_beam))
            self._block = (DEDOPP_BLOCK,)

    def execute(self, data_array: DataArray, dd_shifts_gpu: cp.ndarray, boxcar_size: int = 1):
        """Execute kernel to compute dedoppler array.

        Args:
            data_array (DataArray): Input data, shape (N_time, N_beam, N_chan)
            dd_shifts_gpu (cp.ndarray): Total channel shift at t=T for each trial, int32, length N_dopp
            boxcar_size (int): Width of frequency boxcar to apply before dedoppler (1 = none)

        Returns:
            cp.ndarray or tuple[cp.ndarray, cp.ndarray]: Workspace dedoppler buffer(s).
        """
        ws = self.workspace

        d_gpu = cp.ascontiguousarray(cp.asarray(data_array.data), dtype=cp.float32)
        if d_gpu.shape != (self.N_time, self.N_beam, self.N_chan):
            raise RuntimeError(
                f"DedopplerMan: data shape {d_gpu.shape} does not match init() "
                f"({self.N_time}, {self.N_beam}, {self.N_chan})"
            )

        if boxcar_size > 1:
            d_gpu = apply_boxcar(d_gpu, boxcar_size=boxcar_size, axis=2, mode='gaussian')

        shifts = cp.ascontiguousarray(dd_shifts_gpu, dtype=cp.int32)
        if shifts.size != self.N_dopp:
            raise RuntimeError(f"DedopplerMan: got {shifts.size} shifts, expected {self.N_dopp}")

        T = self.N_time
        if self.kernel in ('kurtosis', 'ddsk'):
            df_hz = abs(float(data_array.frequency.step.to('Hz').value))
            dt_s = float(data_array.time.step.to('s').value)
            N_acc = max(1, int(round(2.0 * dt_s * df_hz)))
            logger.debug(f'dedoppler {self.kernel}: rescaling SK by N_acc={N_acc}')
        else:
            N_acc = 1

        out_a = ws['dedopp']
        out_b = ws['dedopp_sk'] if self.kernel == 'ddsk' else ws['dedopp']
        _KERNELS[self.kernel](
            self._grid,
            self._block,
            (
                d_gpu,
                out_a,
                out_b,
                shifts,
                np.int32(self.N_chan),
                np.int32(T),
                np.int32(self.N_beam),
                np.int32(self.N_dopp),
                np.float32(N_acc),
            ),
        )

        if self.kernel == 'ddsk':
            return ws['dedopp'], ws['dedopp_sk']
        return ws['dedopp']
