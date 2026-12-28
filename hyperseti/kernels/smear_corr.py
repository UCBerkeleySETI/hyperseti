from __future__ import annotations

import cupy as cp
import numpy as np

from .kernel_manager import KernelManager, MAX_GRID_YZ, ceil_div
from ..data_array import DataArray

# Threads per block along frequency
SMEAR_BLOCK = 256

smear_corr_kernel = cp.RawKernel(r'''
extern "C" __global__
void smearCorrKernel(const float* __restrict__ idata, float* __restrict__ odata,
                     const int* __restrict__ N_chan_smear, const int boxcar,
                     const int F, const int D, const int B)
{
    /* Matched filter along frequency for each (drift trial, beam) row of a dedoppler plane.

     The filter is a `boxcar`-channel signal-width boxcar convolved with the row's
     N_smear-channel smearing boxcar: a trapezoid of length L = boxcar + N_smear - 1 with
     weights w_k = min(k + 1, boxcar, N_smear, L - k), starting boxcar/2 + N_smear/2
     channels below f. The output is sum(w x) / sqrt(sum(w^2)) over the in-band part of
     the window, so white noise keeps unit variance (also where the window is truncated
     at the band edge) and S/N stays calibrated for any combination of the two.

     F: N_frequency channels, D: N_dedopp steps, B: N_beams
     idata, odata: (D x B x F); N_chan_smear: per drift trial (length D), >= 1

     Grid: x -> frequency tile of 256, y -> dedoppler trial (grid-stride), z -> beam
    */
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.z;

    // One block of 256 channels plus a halo of up to 1023 (SMEM_MAX_WINDOW - 1)
    __shared__ float smem[256 + 1023];

    for (int d = blockIdx.y; d < D; d += gridDim.y) {
        const int S = max(N_chan_smear[d], 1);
        const int L = boxcar + S - 1;
        const int start = boxcar / 2 + S / 2;          // window covers [f - start, f - start + L)
        const long long row = ((long long)d * B + b) * F;

        if (L <= 1) {
            if (f < F) odata[row + f] = idata[row + f];
            continue;
        }

        const bool tiled = (L <= 1024);
        const int tile_start = (int)blockIdx.x * 256 - start;
        if (tiled) {
            for (int i = threadIdx.x; i < 256 + L - 1; i += 256) {
                const int c = tile_start + i;
                smem[i] = (c >= 0 && c < F) ? idata[row + c] : 0.0f;
            }
            __syncthreads();
        }

        if (f < F) {
            float acc = 0.0f, wsq = 0.0f;
            for (int k = 0; k < L; k++) {
                const int c = f - start + k;
                if (c < 0 || c >= F) continue;
                const float w = (float)min(min(k + 1, L - k), min(boxcar, S));
                const float x = tiled ? smem[c - tile_start] : idata[row + c];
                acc += w * x;
                wsq += w * w;
            }
            odata[row + f] = (wsq > 0.0f) ? acc * rsqrtf(wsq) : 0.0f;
        }
        if (tiled) __syncthreads();
    }
}
''', 'smearCorrKernel')


smear_max_kernel = cp.RawKernel(r'''
extern "C" __global__
void smearMaxKernel(const float* __restrict__ idata,
                    float* __restrict__ maxval,
                    int* __restrict__ maxidx,
                    float* __restrict__ rankval,
                    const int* __restrict__ N_chan_smear,
                    const int boxcar,
                    const float threshold,
                    const int use_mean_rank,
                    const int F, const int D, const int B)
{
    /* Fused matched-filter + per-channel maximum over drift trials (replaces
     smearCorrKernel + maxKernel without materializing the (D, B, F) filtered plane).
     When use_mean_rank != 0, trials above threshold are ranked by val / sqrt(S)
     (per-smearing-channel mean) so wide stationary signals do not bias to +-max_dd,
     while maxval still stores the calibrated matched-filter S/N.
     Grid: x -> frequency tile of 256, y -> 1, z -> beam.
    */
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.z;
    if (D <= 0) return;

    __shared__ float smem[256 + 1023];

    float best = nanf("");
    float best_score = -1e30f;
    int best_d = 0;
    int best_S = 1;
    bool any_above = false;

    for (int d = 0; d < D; d++) {
        const int S = max(N_chan_smear[d], 1);
        const int L = boxcar + S - 1;
        const int start = boxcar / 2 + S / 2;
        const long long row = ((long long)d * B + b) * F;

        float val;
        if (L <= 1) {
            val = (f < F) ? idata[row + f] : nanf("");
        } else {
            const bool tiled = (L <= 1024);
            const int tile_start = (int)blockIdx.x * 256 - start;
            if (tiled) {
                for (int i = threadIdx.x; i < 256 + L - 1; i += 256) {
                    const int c = tile_start + i;
                    smem[i] = (c >= 0 && c < F) ? idata[row + c] : 0.0f;
                }
                __syncthreads();
            }

            if (f < F) {
                float acc = 0.0f, wsq = 0.0f;
                const int min_bs = min(boxcar, S);
                for (int k = 0; k < L; k++) {
                    const int c = f - start + k;
                    if (c < 0 || c >= F) continue;
                    const float w = (float)min(min(k + 1, L - k), min_bs);
                    const float x = tiled ? smem[c - tile_start] : idata[row + c];
                    acc += w * x;
                    wsq += w * w;
                }
                val = (wsq > 0.0f) ? acc * rsqrtf(wsq) : 0.0f;
            } else {
                val = nanf("");
            }
            if (tiled) __syncthreads();
        }

        if (f < F) {
            if (!use_mean_rank) {
                if (d == 0 || (isnan(best) && !isnan(val)) || val > best) {
                    best = val;
                    best_d = d;
                }
            } else if (!isnan(val)) {
                const bool above = (val > threshold);
                const float score = (S > 1) ? (val * rsqrtf((float)S)) : val;
                if (above) {
                    if (!any_above || score > best_score ||
                        (score == best_score && (S < best_S || (S == best_S && val > best)))) {
                        any_above = true;
                        best = val;
                        best_score = score;
                        best_d = d;
                        best_S = S;
                    }
                } else if (!any_above) {
                    if (isnan(best) || val > best) {
                        best = val;
                        best_d = d;
                        best_S = S;
                    }
                }
            }
        }
    }

    if (f < F) {
        const long long out_off = (long long)b * F + f;
        maxval[out_off] = best;
        maxidx[out_off] = best_d;
        if (use_mean_rank) {
            rankval[out_off] = any_above ? best_score : -1e30f;
        }
    }
}
''', 'smearMaxKernel')


class SmearCorrMan(KernelManager):
    """Kernel manager for smearing correction.

    Applies a combined signal-width and per-drift smearing matched filter along the
    frequency axis of a dedoppler plane (see ``smearCorrKernel``).
    """

    def __init__(self) -> None:
        """Create the manager; dimensions are set by the first ``init()`` call."""
        super().__init__('SmearCorrMan')
        self.N_chan = None
        self.N_beam = None
        self.N_dedopp = None
        self._max_shape = None

    def init(self, N_dedopp: int, N_beam: int, N_chan: int) -> None:
        """Initialize (or reinitialize) kernel workspace and launch dimensions.

        Allocates a float32 output buffer ``workspace['odata']`` of shape
        (N_dedopp, N_beam, N_chan). Calling again with the same shape is a no-op.

        Args:
            N_dedopp (int): Number of dedoppler trials in input data.
            N_beam (int): Number of beams in input data.
            N_chan (int): Number of frequency channels.

        Raises:
            RuntimeError: If ``N_beam`` exceeds the CUDA grid limit (``MAX_GRID_YZ``).
        """
        if N_beam > MAX_GRID_YZ:
            raise RuntimeError(f"SmearCorrMan: N_beam={N_beam} exceeds CUDA grid limit ({MAX_GRID_YZ})")

        reinit = (
            'odata' not in self.workspace
            or N_chan != self.N_chan
            or N_beam != self.N_beam
            or N_dedopp != self.N_dedopp
        )

        if reinit:
            self.N_chan = N_chan
            self.N_beam = N_beam
            self.N_dedopp = N_dedopp

            self.workspace.clear()
            self._max_shape = None
            self.workspace['odata'] = cp.empty((N_dedopp, N_beam, N_chan), dtype=cp.float32)

            F_grid = ceil_div(N_chan, SMEAR_BLOCK) if N_chan > 0 else 0
            D_grid = min(N_dedopp, MAX_GRID_YZ) if N_dedopp > 0 else 0
            self._grid = (int(F_grid), int(D_grid), int(N_beam))
            self._block = (SMEAR_BLOCK,)

    def execute(self, dedopp_array: DataArray, boxcar_size: int = 1, smear: bool = True,
                idata: cp.ndarray | None = None) -> DataArray:
        """Apply the combined (boxcar_size, smearing) matched filter to a dedoppler array.

        The output is normalised by sqrt(sum of squared filter weights), so unit-variance
        noise stays at unit variance.

        Args:
            dedopp_array (DataArray): Dedoppler output (drift, beam, frequency), shape
                (N_dedopp, N_beam, N_chan), unit-noise rows. Its ``.data`` is replaced.
            boxcar_size (int): Signal-width boxcar in channels (values below 1 are treated as 1).
            smear (bool): Also apply the per-drift smearing boxcar (width from
                ``smearing_nchan``).
            idata (cp.ndarray): Optional input array to filter instead of
                ``dedopp_array.data``, same shape; cast to contiguous float32.

        Returns:
            DataArray: dedopp_array with .data set to the filtered workspace buffer
            (float32, reused by the next ``execute()``).

        Raises:
            RuntimeError: If the input shape does not match ``init()``.
        """
        if 'odata' not in self.workspace:
            raise RuntimeError("SmearCorrMan.init() must be called before execute()")
        n_smear = smearing_nchan(dedopp_array) if smear else np.ones(self.N_dedopp, dtype='int32')
        smearing_nchan_gpu = cp.asarray(n_smear, dtype=cp.int32)
        if smearing_nchan_gpu.size != self.N_dedopp:
            raise RuntimeError(
                f"SmearCorrMan: smearing_nchan length {smearing_nchan_gpu.size} does not match "
                f"N_dedopp={self.N_dedopp}"
            )

        src = dedopp_array.data if idata is None else idata
        idata = cp.ascontiguousarray(src, dtype=cp.float32)
        if idata.shape != (self.N_dedopp, self.N_beam, self.N_chan):
            raise RuntimeError(
                f"SmearCorrMan: data shape {idata.shape} does not match init() "
                f"({self.N_dedopp}, {self.N_beam}, {self.N_chan})"
            )
        if self.N_chan == 0 or self.N_beam == 0 or self.N_dedopp == 0:
            dedopp_array.data = self.workspace['odata']
            return dedopp_array
        if idata.data.ptr == self.workspace['odata'].data.ptr:
            idata = idata.copy()

        smear_corr_kernel(
            self._grid,
            self._block,
            (
                idata,
                self.workspace['odata'],
                smearing_nchan_gpu,
                np.int32(max(int(boxcar_size), 1)),
                np.int32(self.N_chan),
                np.int32(self.N_dedopp),
                np.int32(self.N_beam),
            ),
        )
        dedopp_array.data = self.workspace['odata']
        return dedopp_array

    def reduce_max(self, dedopp_array: DataArray, boxcar_size: int = 1,
                   smear: bool = True,
                   threshold: float | None = None) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Fused matched-filter + per-channel maximum over drift trials without allocating odata.

        Computes per-channel maxima and argmax drift indices without materializing the
        ``(N_dedopp, N_beam, N_chan)`` output buffer. When ``threshold`` is given and
        ``smear=True``, above-threshold drift trials are ranked by ``val / sqrt(S)``
        (per-smearing-channel mean) in ``workspace['rankval']`` so wide stationary
        signals do not bias toward ``+-max_dd``, while ``maxval`` keeps calibrated S/N.

        Args:
            dedopp_array (DataArray): Unfiltered dedoppler plane, shape ``(D, B, F)``.
            boxcar_size (int): Signal-width boxcar in channels (>= 1).
            smear (bool): Apply the per-drift smearing boxcar.
            threshold (float | None): Optional detection threshold enabling mean-per-smear
                ranking (stored in ``self.workspace['rankval']``).

        Returns:
            tuple[cp.ndarray, cp.ndarray, cp.ndarray]: ``(maxval, maxidx, n_smear_gpu)``
            where ``maxval`` (float32) and ``maxidx`` (int32) have shape ``(B, F)`` and
            ``n_smear_gpu`` (int32) has shape ``(D,)``.
        """
        idata = cp.ascontiguousarray(dedopp_array.data, dtype=cp.float32)
        D, B, F = idata.shape
        if B > MAX_GRID_YZ:
            raise RuntimeError(f"SmearCorrMan: N_beam={B} exceeds CUDA grid limit ({MAX_GRID_YZ})")

        n_smear = smearing_nchan(dedopp_array) if smear else np.ones(D, dtype='int32')
        smearing_nchan_gpu = cp.asarray(n_smear, dtype=cp.int32)

        use_mean_rank = int(threshold is not None and smear)
        if 'maxval' not in self.workspace or self._max_shape != (B, F):
            self.workspace['maxval'] = cp.empty((B, F), dtype=cp.float32)
            self.workspace['maxidx'] = cp.empty((B, F), dtype=cp.int32)
            self.workspace['rankval'] = cp.empty((B, F), dtype=cp.float32)
            self._max_shape = (B, F)

        maxval = self.workspace['maxval']
        maxidx = self.workspace['maxidx']
        rankval = self.workspace['rankval']
        if F > 0 and B > 0 and D > 0:
            grid = (int(ceil_div(F, SMEAR_BLOCK)), 1, int(B))
            smear_max_kernel(
                grid,
                (SMEAR_BLOCK,),
                (
                    idata,
                    maxval,
                    maxidx,
                    rankval,
                    smearing_nchan_gpu,
                    np.int32(max(int(boxcar_size), 1)),
                    np.float32(threshold if threshold is not None else 0.0),
                    np.int32(use_mean_rank),
                    np.int32(F),
                    np.int32(D),
                    np.int32(B),
                ),
            )
        return maxval, maxidx, smearing_nchan_gpu


# Added to the channels drifted per sample before truncation (dedoppler.smearing_width)
SMEARING_WIDTHS = {'floor': 0.0, 'nearest': 0.5, 'next': 1.0}
DEFAULT_SMEARING_WIDTH = 'next'


def smearing_nchan(dedopp_array: DataArray) -> np.ndarray:
    """Channels a signal drifts during one time sample, per drift trial (int, >= 1).

    The time sample is ``attrs['integration_time'] / attrs['n_integration']``, as set
    by ``hyperseti.dedoppler.dedoppler``.

    Args:
        dedopp_array (DataArray): Dedoppler array with a ``drift_rate`` scale in Hz/s.

    Returns:
        np.ndarray: int32 smearing width in channels, shape (N_dedopp,), at least 1. The channels
        drifted per sample are truncated ('floor'), rounded ('nearest'), or truncated plus one
        ('next'), as ``attrs['smearing_width']`` says (default 'next').
        A tone also covers part of the channels at both ends of its path through a sample, which is
        why 'next' keeps the most S/N.
    """
    drates = np.asarray(dedopp_array.drift_rate, dtype='float64')
    df = float(dedopp_array.frequency.step.to('Hz').value)
    dt = float(dedopp_array.attrs['integration_time'].to('s').value) / dedopp_array.attrs['n_integration']
    # 1e-9 keeps widths that fall short of a whole number only through rounding errors
    extra = SMEARING_WIDTHS[dedopp_array.attrs.get('smearing_width', DEFAULT_SMEARING_WIDTH)]
    return np.maximum(np.floor(np.abs(dt * drates / df) + extra + 1e-9).astype('int32'), 1)


def apply_smear_corr(dedopp_array: DataArray, mm: SmearCorrMan | None = None) -> DataArray:
    """Apply smearing correction.

    An optimal boxcar is applied per row of drift rate. This retrieves
    a sensitivity increase of sqrt(boxcar_size) for a smeared signal.
    (Still down a sqrt(boxcar_size) compared to no smearing case).

    Args:
        dedopp_array (DataArray): Array to apply boxcar filters to.
        mm (SmearCorrMan): Pre-initialized kernel manager (optional; a new one is
            created if ``None``).

    Returns:
        DataArray: Array with boxcar filters applied.
    """
    if isinstance(mm, SmearCorrMan):
        sc = mm
    else:
        sc = SmearCorrMan()
    sc.init(*dedopp_array.shape)
    return sc.execute(dedopp_array, boxcar_size=1, smear=True)
