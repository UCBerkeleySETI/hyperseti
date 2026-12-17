import cupy as cp
import numpy as np

from .kernel_manager import KernelManager
from ..data_array import DataArray

# Threads per block along frequency
SMEAR_BLOCK = 256
# CUDA limit on gridDim.y / gridDim.z
MAX_GRID_YZ = 65535

smear_corr_kernel = cp.RawKernel(r'''
extern "C" __global__
void smearCorrKernel(const float* __restrict__ idata, float* __restrict__ odata,
                     const int* __restrict__ N_chan_smear, const int F, const int D, const int B)
{
    /* Apply boxcar smearing correction along frequency for each (drift trial, beam).

     F: N_frequency channels
     D: N_dedopp steps
     B: N_beams

     *idata: Data array, (D x B x F) shape
     *odata: Data array, (D x B x F) shape
     *N_chan_smear: Number of channels smearing (one entry per drift trial, length D)

     Grid: x -> frequency tile, y -> dedoppler trial (grid-stride), z -> beam
    */
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.z;

    // Shared memory holds one block of SMEAR_BLOCK=256 channels plus up to SMEAR_BLOCK-1 halo
    __shared__ float smem[2 * 256];

    for (int d = blockIdx.y; d < D; d += gridDim.y) {
        const int N_smear = N_chan_smear[d];
        const long long row = ((long long)d * B + b) * F;

        if (N_smear <= 1) {
            if (f < F) {
                odata[row + f] = idata[row + f];
            }
        } else if (N_smear <= 256) {
            const int half = N_smear / 2;
            const int tile_start = (int)blockIdx.x * 256 - half;
            const int tile_len = 256 + N_smear - 1;

            for (int i = threadIdx.x; i < tile_len; i += 256) {
                const int c = tile_start + i;
                smem[i] = (c >= 0 && c < F) ? idata[row + c] : 0.0f;
            }
            __syncthreads();

            if (f < F) {
                const int c_lo = max(0, f - half);
                const int c_hi = min(F, f - half + N_smear);
                float movsum = 0.0f;
                for (int c = c_lo; c < c_hi; c++) {
                    movsum += smem[c - tile_start];
                }
                odata[row + f] = movsum * rsqrtf((float)(c_hi - c_lo));
            }
            __syncthreads();
        } else {
            const int half = N_smear / 2;
            if (f < F) {
                const int c_lo = max(0, f - half);
                const int c_hi = min(F, f - half + N_smear);
                float movsum = 0.0f;
                for (int c = c_lo; c < c_hi; c++) {
                    movsum += idata[row + c];
                }
                odata[row + f] = movsum * rsqrtf((float)(c_hi - c_lo));
            }
        }
    }
}
''', 'smearCorrKernel')


class SmearCorrMan(KernelManager):
    """Kernel manager for smearing correction."""

    def __init__(self):
        super().__init__('SmearCorrMan')
        self.N_chan = None
        self.N_beam = None
        self.N_dedopp = None

    def init(self, N_dedopp: int, N_beam: int, N_chan: int):
        """Initialize (or reinitialize) kernel workspace and launch dimensions.

        Args:
            N_dedopp (int): Number of dedoppler trials in input data
            N_beam (int): Number of beams in input data
            N_chan (int): Number of frequency channels
        """
        if N_beam > MAX_GRID_YZ:
            raise RuntimeError(f"SmearCorrMan: N_beam={N_beam} exceeds CUDA grid limit ({MAX_GRID_YZ})")

        reinit = (
            N_chan != self.N_chan
            or N_beam != self.N_beam
            or N_dedopp != self.N_dedopp
        )

        if reinit:
            self.N_chan = N_chan
            self.N_beam = N_beam
            self.N_dedopp = N_dedopp

            self.workspace.clear()
            self.workspace['odata'] = cp.empty((N_dedopp, N_beam, N_chan), dtype=cp.float32)

            F_grid = (N_chan + SMEAR_BLOCK - 1) // SMEAR_BLOCK
            D_grid = min(N_dedopp, MAX_GRID_YZ) if N_dedopp > 0 else 1
            self._grid = (int(F_grid), int(D_grid), int(N_beam))
            self._block = (SMEAR_BLOCK,)

    def execute(self, dedopp_array: DataArray) -> DataArray:
        """Execute kernel on dedoppler data array."""
        drates = cp.asarray(np.asarray(dedopp_array.drift_rate))
        df = float(dedopp_array.frequency.step.to('Hz').value)
        dt = float(dedopp_array.attrs['integration_time'].to('s').value) / dedopp_array.attrs['n_integration']
        smearing_nchan_gpu = cp.abs(dt * drates / df).astype(cp.int32)

        idata = cp.ascontiguousarray(dedopp_array.data, dtype=cp.float32)
        if idata.shape != (self.N_dedopp, self.N_beam, self.N_chan):
            raise RuntimeError(
                f"SmearCorrMan: data shape {idata.shape} does not match init() "
                f"({self.N_dedopp}, {self.N_beam}, {self.N_chan})"
            )
        if idata.data.ptr == self.workspace['odata'].data.ptr:
            idata = idata.copy()

        smear_corr_kernel(
            self._grid,
            self._block,
            (
                idata,
                self.workspace['odata'],
                smearing_nchan_gpu,
                np.int32(self.N_chan),
                np.int32(self.N_dedopp),
                np.int32(self.N_beam),
            ),
        )
        dedopp_array.data = self.workspace['odata']
        return dedopp_array


def apply_smear_corr(dedopp_array: DataArray, mm: SmearCorrMan = None) -> DataArray:
    """Apply smearing correction.

    An optimal boxcar is applied per row of drift rate. This retrieves
    a sensitivity increase of sqrt(boxcar_size) for a smeared signal.
    (Still down a sqrt(boxcar_size) compared to no smearing case).

    Args:
        dedopp_array (DataArray): Array to apply boxcar filters to
        mm (SmearCorrMan): Pre-initialized kernel manager (optional)

    Returns:
        DataArray: Array with boxcar filters applied.
    """
    if isinstance(mm, SmearCorrMan):
        sc = mm
    else:
        sc = SmearCorrMan()
    sc.init(*dedopp_array.shape)
    return sc.execute(dedopp_array)
