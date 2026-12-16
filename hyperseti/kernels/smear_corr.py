import cupy as cp
import numpy as np

from .kernel_manager import KernelManager
from ..data_array import DataArray

# Threads per block along frequency
SMEAR_BLOCK = 256

smear_corr_kernel = cp.RawKernel(r'''
extern "C" __global__
void smearCorrKernel(const float* __restrict__ idata, float* __restrict__ odata,
                     const int* __restrict__ N_chan_smear, const int F, const int D, const int B)
{
    /* Each thread applies the smearing correction for one (channel, beam) over all drift trials

     F: N_frequency channels
     D: N_dedopp steps
     B: N_beams

     *idata: Data array, (D x B x F) shape
     *odata: Data array, (D x B x F) shape
     *N_chan_smear: Number of channels smearing (one entry per drift trial, length D)

     Grid: x -> frequency (guarded by f < F), y -> beam
    */
    const int f = blockIdx.x * blockDim.x + threadIdx.x;   // frequency index
    const int b = blockIdx.y;                              // beam index
    if (f >= F) return;

    for (int d = 0; d < D; d++) {
        const long long idx = ((long long)d * B + b) * F + f;
        const int N_smear = N_chan_smear[d];
        const int half = N_smear / 2;

        // Moving sum over the smearing width, if the whole window lies within this row
        if (N_smear > 1 && f - half >= 0 && f + half < F) {
            float movsum = 0;
            for (int i = 0; i < N_smear; i++) {
                movsum += idata[idx + i - half];
            }
            odata[idx] = movsum * rsqrtf((float)N_smear);
        } else {
            odata[idx] = idata[idx];
        }
    }
}
''', 'smearCorrKernel')


class SmearCorrMan(KernelManager):
    """ Kernel manager for smearing correction """
    def __init__(self):
        super().__init__('SmearCorrMan')
        self.N_chan    = None
        self.N_beam    = None
        self.N_dedopp  = None
    
    def init(self, N_dedopp: int, N_beam: int, N_chan: int):
        """ Initialize (or reinitialize) kernel 
        
        Args:
            N_dedopp (int): Number of dedoppler trials in input data
            N_beam (int): Number of beams in input data
            N_chan (int): Number of frequency channels
        """
        reinit = False
        if N_chan != self.N_chan: reinit = True
        if N_beam != self.N_beam: reinit = True
        if N_dedopp != self.N_dedopp: reinit = True

        if reinit:
            self.N_chan    = N_chan
            self.N_beam    = N_beam
            self.N_dedopp  = N_dedopp

            odata = np.zeros(shape=(N_dedopp, N_beam, N_chan), dtype='float32')
            self.workspace['odata'] = cp.asarray(odata)

            # ceil(F / block) along frequency, one grid row per beam
            F_grid = (N_chan + SMEAR_BLOCK - 1) // SMEAR_BLOCK
            self._grid  = (int(F_grid), int(N_beam))
            self._block = (SMEAR_BLOCK, )

    def execute(self, dedopp_array: DataArray) -> DataArray:
        """ Execute kernel on dedoppler data array """
        drates = cp.asarray(dedopp_array.drift_rate.data)
        df = dedopp_array.frequency.step.to('Hz').value
        dt = dedopp_array.metadata['integration_time'].to('s').value / dedopp_array.metadata['n_integration']
        smearing_nchan = cp.abs(dt * drates / df).astype('int32')
        smearing_nchan_gpu = cp.asarray(smearing_nchan)

        idata = cp.ascontiguousarray(dedopp_array.data, dtype=cp.float32)
        smear_corr_kernel(self._grid, self._block,
                          (idata, self.workspace['odata'], smearing_nchan_gpu,
                           np.int32(self.N_chan), np.int32(self.N_dedopp), np.int32(self.N_beam)))
        dedopp_array.data = self.workspace['odata']
        return dedopp_array


def apply_smear_corr(dedopp_array: DataArray, mm: SmearCorrMan=None) -> DataArray:
    """ Apply smearing correction 

    An optimal boxcar is applied per row of drift rate. This retrieves
    a sensitivity increase of sqrt(boxcar_size) for a smeared signal.
    (Still down a sqrt(boxcar_size) compared to no smearing case).
    
    Args:
        data_array (DataArray): Array to apply boxcar filters to
        mm (SmearCorrMan): Pre-initialized kernel manager (optional)
    
    Returns:
         data_array (DataArray): Array with boxcar filters applied.

    Notes:
        This is a GPU kernel version of dedoppler.apply_boxcar_drift
    """
    if isinstance(mm, SmearCorrMan):
        sc = mm
    else:
        sc = SmearCorrMan()
    sc.init(*dedopp_array.shape)
    dedopp_array = sc.execute(dedopp_array)
    return dedopp_array
