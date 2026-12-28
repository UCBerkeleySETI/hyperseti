from __future__ import annotations

import cupy as cp
import numpy as np

from ..core.data_array import DataArray
from ..utils.filter import apply_boxcar
from ..utils.log import get_logger
from ..utils.stats import n_accumulations, sk_offset
from .kernel_manager import KernelManager, MAX_GRID_YZ, ceil_div

logger = get_logger('hyperseti.dedoppler')

# Threads per block along the frequency axis
DEDOPP_BLOCK = 256
# Number of drift trials processed per thread per grid-stride iteration
D_TILE = 4

# Shared CUDA source for the three dedoppler kernels.
#
# Data layout:  data   (T, B, F) float32, C-contiguous
#               dedopp (D, B, F) float32, C-contiguous
# Grid layout:  x -> frequency channel (one thread per channel, guarded by f < F)
#               y -> dedoppler trial tiles of size D_TILE (grid-stride loop)
#               z -> beam
#
# The drift path for trial d starts at channel f and is offset by
# round(shift[d] * t / (T - 1)) channels at timestep t, so shift[d] is the total shift between
# the first and last samples (see hyperseti.utils.drift.drift_offsets) (rounded half away from zero, so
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
            const float* __restrict__ sk_offset,
            const float* __restrict__ time_offset,
            const unsigned char* __restrict__ blank_mask,
            float* __restrict__ out_a,
            float* __restrict__ out_b,
            const int* __restrict__ shift,
            const int F, const int T, const int B, const int D,
            const float n_acc, const int min_valid,
            const int has_sk_offset, const int has_time_offset,
            const int has_blank_mask)
{{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;   // frequency channel
    const int b = blockIdx.z;                              // beam
    if (f >= F) return;                                    // remainder guard

    const long long t_stride = (long long)B * F;
    const float* __restrict__ d_beam = data + (long long)b * F;
    const float* __restrict__ sk_b = has_sk_offset ? (sk_offset + (long long)b * F) : 0;
    const float* __restrict__ t_off_b = has_time_offset ? (time_offset + (long long)b * T) : 0;
    const bool valid0 = (!has_blank_mask || blank_mask[(long long)b * F + f] == 0);
    // At t = 0 every trial samples channel f, so load once and reuse across trials
    const float v0 = valid0 ? d_beam[f] : 0.0f;
    {init_sk_v0}
    const int d_stride = gridDim.y * 4;

    for (int d0 = blockIdx.y * 4; d0 < D; d0 += d_stride) {{
        const int n_rem = min(4, D - d0);
        const int Tm = (T > 1) ? (T - 1) : 1;   // sample intervals spanned by the path
        int sgn[4], q_step[4], r_step[4], q[4], r[4], n_valid[4];
        float S1[4];
        {decl_sk}

        #pragma unroll
        for (int k = 0; k < 4; k++) {{
            if (k < n_rem) {{
                const int s = shift[d0 + k];
                sgn[k] = (s < 0) ? -1 : 1;
                const int as = (s < 0) ? -s : s;
                q_step[k] = as / Tm;
                r_step[k] = as % Tm;
                // Offset round(|s| * t / Tm) = floor((|s| * t + Tm/2) / Tm): q and r are the
                // quotient and remainder of (|s| * t + Tm/2) / Tm, here at t = 1
                q[k] = (as + Tm / 2) / Tm;
                r[k] = (as + Tm / 2) % Tm;
            }} else {{
                sgn[k] = 1;
                q_step[k] = 0;
                r_step[k] = 0;
                q[k] = 0;
                r[k] = 0;
            }}
            S1[k] = v0;
            {init_sk_k}
            n_valid[k] = valid0 ? 1 : 0;
        }}

        for (int t = 1; t < T; t++) {{
            const float* __restrict__ d_t = d_beam + (long long)t * t_stride;
            const unsigned char* __restrict__ bm_t =
                has_blank_mask ? (blank_mask + (long long)t * t_stride + (long long)b * F) : 0;
            {load_t_off}
            #pragma unroll
            for (int k = 0; k < 4; k++) {{
                if (k < n_rem) {{
                    const int chan = f + sgn[k] * q[k];
                    if (chan >= 0 && chan < F && (!has_blank_mask || bm_t[chan] == 0)) {{
                        const float v = d_t[chan];
                        S1[k] += v;
                        {accum_s2}
                        n_valid[k] += 1;
                    }}
                    q[k] += q_step[k];
                    r[k] += r_step[k];
                    if (r[k] >= Tm) {{ r[k] -= Tm; q[k] += 1; }}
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

# Sum along path, normalised by sqrt(n_valid) when n_valid >= min_valid
_STORE_DD = 'out_a[o] = (n_valid[k] >= min_valid) ? (S1[k] * rsqrtf((float)n_valid[k])) : 0.0f;'
# Spectral kurtosis along path using actual n_valid samples, guarding S1_sk == 0 and n_valid <= 1
_STORE_SK = (
    'if (n_valid[k] > 1 && S1_sk[k] != 0.0f) {\n'
    '                    const float fn = (float)n_valid[k];\n'
    '                    const float sk_scale = (n_acc * fn + 1.0f) / (fn - 1.0f);\n'
    '                    out_a[o] = sk_scale * (fn * (S2[k] / (S1_sk[k] * S1_sk[k])) - 1.0f);\n'
    '                } else {\n'
    '                    out_a[o] = nanf("");\n'
    '                }'
)
_STORE_DDSK = (
    'out_a[o] = (n_valid[k] >= min_valid) ? (S1[k] * rsqrtf((float)n_valid[k])) : 0.0f;\n'
    '                if (n_valid[k] > 1 && S1_sk[k] != 0.0f) {\n'
    '                    const float fn = (float)n_valid[k];\n'
    '                    const float sk_scale = (n_acc * fn + 1.0f) / (fn - 1.0f);\n'
    '                    out_b[o] = sk_scale * (fn * (S2[k] / (S1_sk[k] * S1_sk[k])) - 1.0f);\n'
    '                } else {\n'
    '                    out_b[o] = nanf("");\n'
    '                }'
)

_INIT_SK_V0 = 'const float v0s = valid0 ? (v0 + (has_sk_offset ? sk_b[f] : 0.0f) + (has_time_offset ? t_off_b[0] : 0.0f)) : 0.0f;'
_LOAD_T_OFF = 'const float t_off_t = has_time_offset ? t_off_b[t] : 0.0f;'
_DECL_SK = 'float S1_sk[4], S2[4];'
_INIT_SK_K = 'S1_sk[k] = v0s; S2[k] = v0s * v0s;'
_ACCUM_SK = (
    'const float vs = v + (has_sk_offset ? sk_b[chan] : 0.0f) + t_off_t;\n'
    '                        S1_sk[k] += vs;\n'
    '                        S2[k] += vs * vs;'
)

dedoppler_kernel = cp.RawKernel(
    _DEDOPP_SRC.format(
        name='dedopplerKernel', init_sk_v0='', load_t_off='', decl_sk='', init_sk_k='',
        accum_s2='', store=_STORE_DD,
    ),
    'dedopplerKernel')

dedoppler_kurtosis_kernel = cp.RawKernel(
    _DEDOPP_SRC.format(
        name='dedopplerKurtosisKernel', init_sk_v0=_INIT_SK_V0, load_t_off=_LOAD_T_OFF,
        decl_sk=_DECL_SK, init_sk_k=_INIT_SK_K, accum_s2=_ACCUM_SK, store=_STORE_SK,
    ),
    'dedopplerKurtosisKernel')

dedoppler_with_kurtosis_kernel = cp.RawKernel(
    _DEDOPP_SRC.format(
        name='dedopplerWithKurtosisKernel', init_sk_v0=_INIT_SK_V0, load_t_off=_LOAD_T_OFF,
        decl_sk=_DECL_SK, init_sk_k=_INIT_SK_K, accum_s2=_ACCUM_SK, store=_STORE_DDSK,
    ),
    'dedopplerWithKurtosisKernel')

_KERNELS = {'dedoppler': dedoppler_kernel,
            'kurtosis':  dedoppler_kurtosis_kernel,
            'ddsk':      dedoppler_with_kurtosis_kernel}


class DedopplerMan(KernelManager):
    """Kernel manager for brute-force dedoppler kernels.

    Wraps three CUDA kernels selected by ``init(kernel=...)``: ``'dedoppler'`` (sum
    along each drift path, normalised by sqrt(number of valid samples)), ``'kurtosis'``
    (spectral kurtosis along each path) and ``'ddsk'`` (both, in one pass).
    """

    def __init__(self) -> None:
        """Create the manager; dimensions are set by the first ``init()`` call."""
        super().__init__('DedopplerMan')
        self.N_time = None
        self.N_chan = None
        self.N_beam = None
        self.N_dopp = None
        self.kernel = None

    def init(self, N_time: int, N_beam: int, N_chan: int, N_dopp: int,
             kernel: str = 'dedoppler') -> None:
        """Initialize (or reinitialize) kernel.

        Allocates float32 output workspace of shape (N_dopp, N_beam, N_chan)
        (``'dedopp'``, plus ``'dedopp_sk'`` for the ``'ddsk'`` kernel). The grid has one
        thread per channel along x, tiles of ``D_TILE`` drift trials along y and one beam
        per z index. Calling again with the same arguments is a no-op.

        Args:
            N_time (int): Number of timesteps in input data.
            N_beam (int): Number of beams in input data.
            N_chan (int): Number of frequency channels.
            N_dopp (int): Number of dedoppler trials.
            kernel (str): One of 'dedoppler', 'kurtosis' or 'ddsk'.

        Raises:
            RuntimeError: If ``kernel`` is unknown or ``N_beam`` exceeds the CUDA grid
                limit (``MAX_GRID_YZ``).
        """
        if kernel not in _KERNELS:
            logger.critical("dedoppler: Unknown kernel={} !!".format(kernel))
            raise RuntimeError("Dedoppler failed, unknown kernel!")
        if N_beam > MAX_GRID_YZ:
            raise RuntimeError(f"DedopplerMan: N_beam={N_beam} exceeds CUDA grid limit ({MAX_GRID_YZ})")

        reinit = (
            not self.workspace
            or N_time != self.N_time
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
            self.workspace['_dummy_f32'] = cp.zeros(1, dtype=cp.float32)
            self.workspace['_dummy_u8'] = cp.zeros(1, dtype=cp.uint8)

            F_grid = ceil_div(N_chan, DEDOPP_BLOCK) if N_chan > 0 else 0
            D_grid = min(ceil_div(N_dopp, D_TILE), MAX_GRID_YZ) if N_dopp > 0 else 0
            self._grid = (int(F_grid), int(D_grid), int(N_beam))
            self._block = (DEDOPP_BLOCK,)

    def execute(self, data_array: DataArray, dd_shifts_gpu: cp.ndarray, boxcar_size: int = 1,
                blank_mask: cp.ndarray | None = None,
                min_valid: int | None = None) -> cp.ndarray | tuple[cp.ndarray, cp.ndarray]:
        """Execute kernel to compute dedoppler array.

        Samples that fall outside [0, N_chan) or are flagged in ``blank_mask`` are
        skipped, and only the remaining (valid) samples are counted. For the kurtosis
        kernels, the per-channel ``level / scale`` from ``data_array.attrs['preprocess']``
        (if present) is added back so SK is computed on the un-normalised power.

        Args:
            data_array (DataArray): Input data, shape (N_time, N_beam, N_chan); cast to
                contiguous float32 on the GPU.
            dd_shifts_gpu (cp.ndarray): Total channel shift between the first and last
                time samples for each trial, int32, shape (N_dopp,).
            boxcar_size (int): Width of frequency boxcar to apply before dedoppler (1 = none).
                The pipeline no longer uses this: it filters the dedoppler
                output instead (hyperseti.processing.dedoppler.apply_matched_filter).
            blank_mask (cp.ndarray): Optional boolean mask (N_time, N_beam, N_chan) of
                blanked pixels; cast to uint8. ``None`` means no samples are blanked.
            min_valid (int): Minimum valid samples along a path for the dedoppler sum to
                be kept; paths with fewer are set to 0. ``None`` means
                max(1, (N_time + 1) // 2).

        Returns:
            cp.ndarray | tuple[cp.ndarray, cp.ndarray]: Workspace buffer(s), float32, shape
            (N_dopp, N_beam, N_chan). The ``'ddsk'`` kernel returns (dedoppler, SK);
            the others return one array. Buffers are reused by the next ``execute()``.
            SK values with fewer than two valid samples are NaN.

        Raises:
            RuntimeError: If the data, shift or mask shapes do not match ``init()``.
        """
        ws = self.workspace
        if not ws or self.N_time is None:
            raise RuntimeError("DedopplerMan.init() must be called before execute()")

        d_gpu = cp.ascontiguousarray(cp.asarray(data_array.data), dtype=cp.float32)
        if d_gpu.shape != (self.N_time, self.N_beam, self.N_chan):
            raise RuntimeError(
                f"DedopplerMan: data shape {d_gpu.shape} does not match init() "
                f"({self.N_time}, {self.N_beam}, {self.N_chan})"
            )

        if self.N_time == 0 or self.N_chan == 0 or self.N_beam == 0 or self.N_dopp == 0:
            return (ws['dedopp'], ws['dedopp_sk']) if self.kernel == 'ddsk' else ws['dedopp']

        if boxcar_size > 1:
            d_gpu = apply_boxcar(d_gpu, boxcar_size=boxcar_size, axis=2, mode='gaussian')

        shifts = cp.ascontiguousarray(dd_shifts_gpu, dtype=cp.int32)
        if shifts.size != self.N_dopp:
            raise RuntimeError(f"DedopplerMan: got {shifts.size} shifts, expected {self.N_dopp}")

        T = self.N_time
        min_valid_eff = max(1, (T + 1) // 2) if min_valid is None else max(1, int(min_valid))

        sk_off_gpu = ws['_dummy_f32']
        has_sk_offset = 0
        t_off_gpu = ws['_dummy_f32']
        has_time_offset = 0
        if self.kernel in ('kurtosis', 'ddsk'):
            N_acc = n_accumulations(data_array) * max(1, int(boxcar_size))
            sk_off = sk_offset(data_array, xp=cp)
            if sk_off is not None:
                if sk_off.shape != (self.N_beam, self.N_chan):
                    raise RuntimeError(
                        f"DedopplerMan: preprocess offset shape {sk_off.shape} does not match "
                        f"({self.N_beam}, {self.N_chan})"
                    )
                if boxcar_size > 1:
                    sk_off = apply_boxcar(sk_off, boxcar_size=boxcar_size, axis=1, mode='gaussian')
                sk_off_gpu = cp.ascontiguousarray(sk_off, dtype=cp.float32)
                has_sk_offset = 1
            pp = data_array.attrs.get('preprocess', None)
            t_off = pp.get('time_offset') if isinstance(pp, dict) else None
            if t_off is not None:
                t_off_arr = cp.ascontiguousarray(cp.asarray(t_off, dtype=cp.float32))
                if t_off_arr.shape == (self.N_beam, T):
                    if boxcar_size > 1:
                        t_off_arr = t_off_arr * np.float32(np.sqrt(boxcar_size))
                    t_off_gpu = t_off_arr
                    has_time_offset = 1
            logger.debug(f'dedoppler {self.kernel}: rescaling SK by N_acc={N_acc}')
        else:
            N_acc = 1

        if blank_mask is not None:
            bm_gpu = cp.ascontiguousarray(cp.asarray(blank_mask, dtype=cp.uint8))
            if bm_gpu.shape != (self.N_time, self.N_beam, self.N_chan):
                raise RuntimeError(
                    f"DedopplerMan: blank_mask shape {bm_gpu.shape} does not match "
                    f"({self.N_time}, {self.N_beam}, {self.N_chan})"
                )
            has_blank_mask = 1
        else:
            bm_gpu = ws['_dummy_u8']
            has_blank_mask = 0

        out_a = ws['dedopp']
        out_b = ws['dedopp_sk'] if self.kernel == 'ddsk' else ws['dedopp']
        _KERNELS[self.kernel](
            self._grid,
            self._block,
            (
                d_gpu,
                sk_off_gpu,
                t_off_gpu,
                bm_gpu,
                out_a,
                out_b,
                shifts,
                np.int32(self.N_chan),
                np.int32(T),
                np.int32(self.N_beam),
                np.int32(self.N_dopp),
                np.float32(N_acc),
                np.int32(min_valid_eff),
                np.int32(has_sk_offset),
                np.int32(has_time_offset),
                np.int32(has_blank_mask),
            ),
        )

        if self.kernel == 'ddsk':
            return ws['dedopp'], ws['dedopp_sk']
        return ws['dedopp']
