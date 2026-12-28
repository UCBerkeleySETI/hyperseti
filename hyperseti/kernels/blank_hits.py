from __future__ import annotations

import cupy as cp
import numpy as np
from .kernel_manager import KernelManager

from ..utils.log import get_logger
logger = get_logger('hyperseti.blanking')

BLANK_BLOCK = 256

blank_hits_kernel = cp.RawKernel(r'''
extern "C" __global__
void blankHitsKernel
    (float* __restrict__ data,
     unsigned char* __restrict__ blank_mask,
     const int* __restrict__ cidx,
     const int* __restrict__ shift,
     const int* __restrict__ N_pad_lower,
     const int* __restrict__ N_pad_upper,
     const int* __restrict__ beam,
     const int F, const int P, const int T, const int B,
     const int has_blank_mask)
{
    /* Each thread blanks one hit along its drift path plus inclusive padding.

     F: N_frequency channels
     P: N_beam (beams / pols in data array)
     T: N_time steps
     B: N_blank (number of hits)
    */
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B) return;

    const int b = beam[tid];
    if (b < 0 || b >= P) return;

    const int c0 = cidx[tid];
    const long long sh = (long long)shift[tid];
    const int n_lo = (N_pad_lower[tid] < 0) ? N_pad_lower[tid] : 0;
    const int n_hi = (N_pad_upper[tid] > 0) ? N_pad_upper[tid] : 0;
    const long long b_off = (long long)b * F;
    const long long t_stride = (long long)P * F;

    for (int t = 0; t < T; t++) {
        // Channel index = start_channel + round(shift * t / (T - 1)) (half away from zero, as
        // in the dedoppler kernel), in 64-bit arithmetic
        const long long Tm = (T > 1) ? (T - 1) : 1;
        const long long ash = (sh < 0) ? -sh : sh;
        const int off = (int)((ash * t + Tm / 2) / Tm);
        const int chan = c0 + ((sh < 0) ? -off : off);
        const int lo = max(0, chan + n_lo);
        const int hi = min(F - 1, chan + n_hi);
        if (lo <= hi) {
            const long long row = (long long)t * t_stride + b_off;
            for (int c = lo; c <= hi; c++) {
                data[row + c] = 0.0f;
                if (has_blank_mask) {
                    blank_mask[row + c] = 1;
                }
            }
        }
    }
}
''', 'blankHitsKernel')


class BlankHitsMan(KernelManager):
    """Kernel manager for GPU hit blanking."""

    def __init__(self) -> None:
        """Create the manager; dimensions are set by the first ``init()`` call."""
        super().__init__('BlankHitsMan')
        self.N_chan = None
        self.N_beam = None
        self.N_time = None
        self.N_blank = None

    def init(self, N_time: int, N_beam: int, N_chan: int, N_blank: int) -> None:
        """Initialize (or reinitialize) kernel launch geometry.

        One CUDA thread is launched per hit, in blocks of up to ``BLANK_BLOCK``
        threads. No workspace is allocated (blanking is in place). Calling again
        with the same dimensions is a no-op.

        Args:
            N_time (int): Number of time steps in the data array.
            N_beam (int): Number of beams (or polarisations) in the data array.
            N_chan (int): Number of frequency channels in the data array.
            N_blank (int): Number of hits to blank. If <= 0, ``execute()`` does nothing.
        """
        reinit = (
            N_chan != self.N_chan
            or N_beam != self.N_beam
            or N_time != self.N_time
            or N_blank != self.N_blank
        )

        if reinit:
            logger.debug("BlankHitsMan: Reinitializing")
            self.N_chan = N_chan
            self.N_beam = N_beam
            self.N_time = N_time
            self.N_blank = N_blank

            if N_blank <= 0:
                self._grid = (0, 1, 1)
                self._block = (1, 1, 1)
            else:
                N_threads = min(int(N_blank), BLANK_BLOCK)
                N_grid = (int(N_blank) + N_threads - 1) // N_threads
                self._grid = (int(N_grid), 1, 1)
                self._block = (int(N_threads), 1, 1)
                logger.debug(f"BlankHitsMan: Kernel shape (grid, block) {self._grid}, {self._block}")

    def execute(self, d_gpu: cp.ndarray, cidxs_gpu: cp.ndarray, dd_shift_gpu: cp.ndarray,
                N_pad_lower: cp.ndarray, N_pad_upper: cp.ndarray,
                beam_gpu: cp.ndarray | None = None,
                blank_mask: cp.ndarray | None = None) -> None:
        """Execute kernel on (time, beam, frequency) data array, blanking in place.

        For each hit, the channels along its drift path (start channel plus
        ``round(shift * t / (N_time - 1))`` at time step t) are set to zero, widened
        by the hit's padding and clipped to the band edges. The per-hit arrays are
        cast to contiguous int32 before launch.

        Args:
            d_gpu (cp.ndarray): Data, shape (N_time, N_beam, N_chan), float32 and
                C-contiguous. Modified in place.
            cidxs_gpu (cp.ndarray): Start channel index of each hit, shape (N_blank,).
            dd_shift_gpu (cp.ndarray): Total drift of each hit across the observation,
                in channels, shape (N_blank,).
            N_pad_lower (cp.ndarray): Lower padding in channels, shape (N_blank,).
                Only negative values take effect (e.g. -3 blanks 3 channels below
                the path); positive values are treated as 0.
            N_pad_upper (cp.ndarray): Upper padding in channels, shape (N_blank,).
                Only positive values take effect; negative values are treated as 0.
            beam_gpu (cp.ndarray): Beam index of each hit, shape (N_blank,). ``None``
                means every hit is in beam 0.
            blank_mask (cp.ndarray): Optional contiguous bool/uint8 array of shape
                ``(N_time, N_beam, N_chan)``; blanked pixels are set to True/1 in place.

        Raises:
            RuntimeError: If ``init()`` was not called, ``d_gpu`` is not float32 and
                C-contiguous, or shapes do not match the dimensions given to ``init()``.
        """
        if self.N_blank is None:
            raise RuntimeError("BlankHitsMan.init() must be called before execute()")
        if self.N_blank <= 0:
            return
        if d_gpu.dtype != cp.float32 or not d_gpu.flags.c_contiguous:
            raise RuntimeError("BlankHitsMan: data must be float32 and C-contiguous (blanking is in place)")
        if d_gpu.shape != (self.N_time, self.N_beam, self.N_chan):
            raise RuntimeError(
                f"BlankHitsMan: data shape {d_gpu.shape} does not match init() "
                f"({self.N_time}, {self.N_beam}, {self.N_chan})"
            )
        if beam_gpu is None:
            beam_gpu = cp.zeros(self.N_blank, dtype=cp.int32)
        for name, arr in (('cidxs_gpu', cidxs_gpu), ('dd_shift_gpu', dd_shift_gpu),
                          ('N_pad_lower', N_pad_lower), ('N_pad_upper', N_pad_upper),
                          ('beam_gpu', beam_gpu)):
            if arr.size < self.N_blank:
                raise RuntimeError(f"BlankHitsMan: {name} has {arr.size} elements, expected >= {self.N_blank}")

        if blank_mask is not None:
            if blank_mask.shape != d_gpu.shape or not blank_mask.flags.c_contiguous:
                raise RuntimeError(
                    f"BlankHitsMan: blank_mask must be C-contiguous with shape {d_gpu.shape}"
                )
            if blank_mask.dtype not in (cp.bool_, cp.uint8):
                raise RuntimeError(f"BlankHitsMan: blank_mask must be bool or uint8, got {blank_mask.dtype}")
            bm_arg = blank_mask.view(cp.uint8)
            has_bm = 1
        else:
            bm_arg = self.workspace.get('_dummy_u8')
            if bm_arg is None:
                bm_arg = cp.zeros(1, dtype=cp.uint8)
                self.workspace['_dummy_u8'] = bm_arg
            has_bm = 0

        blank_hits_kernel(
            self._grid,
            self._block,
            (
                d_gpu,
                bm_arg,
                cp.ascontiguousarray(cidxs_gpu, dtype=cp.int32),
                cp.ascontiguousarray(dd_shift_gpu, dtype=cp.int32),
                cp.ascontiguousarray(N_pad_lower, dtype=cp.int32),
                cp.ascontiguousarray(N_pad_upper, dtype=cp.int32),
                cp.ascontiguousarray(beam_gpu, dtype=cp.int32),
                np.int32(self.N_chan),
                np.int32(self.N_beam),
                np.int32(self.N_time),
                np.int32(self.N_blank),
                np.int32(has_bm),
            ),
        )
