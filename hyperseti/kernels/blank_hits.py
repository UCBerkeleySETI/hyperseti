import cupy as cp
import numpy as np
from .kernel_manager import KernelManager

from ..log import get_logger
logger = get_logger('hyperseti.blanking')

blank_hits_kernel = cp.RawKernel(r'''
extern "C" __global__
    __global__ void blankHitsKernel
        (float *data, int *cidx, int *shift, int *N_pad_lower, int *N_pad_upper, int *beam,
         int F, int P, int T, int B)
        /* Each thread blanks one hit (along its drift path, plus padding)

         N_pad: Padding either side of hit
         F: N_frequency channels
         T: N_time steps
         P: N_beam (beams / pols in data array)
         B: N_blank (number of hits)

         *data: Data array, (T x P x F) shape
         *cidx: Array of frequency channel index at start t=0
         *shift: Array of doppler corrections of length B: total number of channels
                 the hit drifts over T timesteps. The offset at timestep t is
                 trunc(shift * t / T), the same drift path as the dedoppler kernel.
         *beam: Array of beam index for each hit, length B
        */
        {
        
        // Setup thread index
        // Thread index == dedoppler trial index
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;  

        // Index for output array
        
        int chan = 0;
        long long row = 0;
        //printf("TID %d \n", tid);
        if (tid < B) {
          for (int t = 0; t < T; t++) {

            // channel index = start_channel + dedoppler offset at this timestep
            // (integer division truncates toward zero, matching the dedoppler kernel)
            chan = cidx[tid] + (shift[tid] * t) / T;
            // Start of this hit's beam spectrum at timestep t
            row  = ((long long)t * P + beam[tid]) * F;

            // Bounds-check on channel (not flat index), so blanking never spills
            // into the neighbouring timestep's spectrum (see issue #86)
            if (chan >= 0 && chan < F) {
                // blank hit
                data[row + chan] = 0;

                // apply padding. Theoretically neighbouring hits can cause multiple writes
                // to the same memory index, but as we're setting to zero not an issue
                int N_up = N_pad_upper[tid];
                int N_lo = N_pad_lower[tid];

                for (int p = 1; p < N_up; p++) {
                    if (chan + p < F) {
                      data[row + chan + p] = 0.0;
                    }
                  }
                for (int p = -1; p > N_lo; p--) {
                   if (chan + p >= 0) {
                      data[row + chan + p] = 0.0;
                    }
                  }

              } // if 0 <= chan < F
            } // for int t
        } // if idx < B  
    } // blankHitsKernel()

''', 'blankHitsKernel')

class BlankHitsMan(KernelManager):
    def __init__(self):
        super().__init__('BlankHitsMan')
        self.N_chan    = None
        self.N_beam    = None
        self.N_time    = None
        self.N_blank   = None
    
    def init(self, N_time: int, N_beam: int, N_chan: int, N_blank: int):
        """ Initialize (or reinitialize) kernel 
        
        Args:
            N_time (int): Number of timesteps in input data
            N_beam (int): Number of beams in input data
            N_chan (int): Number of frequency channels
        """
        reinit = False
        if N_chan != self.N_chan: reinit = True
        if N_beam != self.N_beam: reinit = True
        if N_time != self.N_time: reinit = True
        if N_blank != self.N_blank: reinit = True

        if reinit:
            logger.debug(f"BlankHitsMan: Reinitializing")
            self.N_chan    = N_chan
            self.N_beam    = N_beam
            self.N_time    = N_time
            self.N_blank   = N_blank

            N_threads = np.min((N_blank, 1024))
            N_grid    = N_blank // N_threads
            if N_blank % N_threads != 0:
                N_grid += 1
            logger.debug(f"BlankHitsMan: Kernel shape (grid, block) {(N_grid, ), (N_threads,)}")

            self._grid  = (N_grid, 1, 1)
            self._block = (N_threads, 1, 1)

    def execute(self, d_gpu: cp.ndarray, cidxs_gpu: cp.ndarray, dd_shift_gpu: cp.ndarray,
                N_pad_lower: cp.ndarray, N_pad_upper: cp.ndarray, beam_gpu: cp.ndarray=None):
        """ Execute kernel on (time, beam, frequency) data array, blanking in place

        Args:
            d_gpu (cp.ndarray): float32 C-contiguous data, shape (N_time, N_beam, N_chan)
            cidxs_gpu (cp.ndarray): Channel index of each hit at t=0 (int32)
            dd_shift_gpu (cp.ndarray): Total channel drift of each hit over N_time steps (int32)
            N_pad_lower, N_pad_upper (cp.ndarray): Padding below / above the path (int32)
            beam_gpu (cp.ndarray): Beam index of each hit (int32). Defaults to beam 0.
        """
        if d_gpu.dtype != cp.float32 or not d_gpu.flags.c_contiguous:
            raise RuntimeError("BlankHitsMan: data must be float32 and C-contiguous (blanking is in place)")
        if beam_gpu is None:
            beam_gpu = cp.zeros(self.N_blank, dtype='int32')
        blank_hits_kernel(self._grid, self._block,
                         (d_gpu, cidxs_gpu, cp.ascontiguousarray(dd_shift_gpu, dtype=cp.int32),
                          N_pad_lower, N_pad_upper,
                          cp.ascontiguousarray(beam_gpu, dtype=cp.int32),
                          np.int32(self.N_chan), np.int32(self.N_beam), np.int32(self.N_time),
                          np.int32(self.N_blank)))
