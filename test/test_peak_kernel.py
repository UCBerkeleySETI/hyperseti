import numpy as np
import cupy as cp
from hyperseti.kernels.peak_finder import PeakFinderMan, peak_find
from hyperseti.processing.preprocess import normalize
from hyperseti.io import from_h5

from hyperseti.test_data import voyager_h5

def find_max_np(a, K):
    """ numpy-based kernel for testing """
    m = np.max(a, axis=0)
    m_idx = np.argmax(a, axis=0)
    m, m_idx

    M         = np.max(m.reshape((-1, K)), axis=1)
    M_offset  = K * np.arange(m.shape[0] // K)
    M_k_idx   = np.argmax(m.reshape((-1, K)), axis=1) 
    M_f_idx   = M_k_idx + M_offset
    M_t_idx   = m_idx[M_k_idx + M_offset] 
    
    return M, M_f_idx, M_t_idx

def find_max_cp(a, K):
    """ Cupy version of numpy kernel """
    a = cp.asarray(a)
    m = cp.max(a, axis=0)
    m_idx = cp.argmax(a, axis=0)
    m, m_idx

    M         = cp.max(m.reshape((-1, K)), axis=1)
    M_offset  = K * cp.arange(m.shape[0] // K)
    M_k_idx   = cp.argmax(m.reshape((-1, K)), axis=1)
    M_f_idx   = M_k_idx + M_offset
    M_t_idx   = m_idx[M_k_idx + M_offset] 
    
    return cp.asnumpy(M), cp.asnumpy(M_f_idx), cp.asnumpy(M_t_idx)


def test_peak_kernel():
    # A simple test array for K=4 kernel
    # Maxvals are [1 2 3 4]
    # Max f_idxs  [0 5 10 15]
    # Max t_idx   [1 0 1 0]
    a = np.array(
        [[0,0,0,0, 0,2,0,0, 0,0,0,0, 0,0,0,4],
        [1,0,0,0,  0,0,0,0, 0,0,3,0, 0,0,0,0]], 
        dtype='float32')
    a_gpu = cp.asarray(a)
    N_chan, N_time, K = 16, 2, 4

    # Test numpy
    maxval_cpu, maxidx_f_cpu, maxidx_t_cpu = find_max_np(a, K)
    print(maxval_cpu, maxidx_f_cpu, maxidx_t_cpu)

    assert np.allclose(maxval_cpu, (1,2,3,4))
    assert np.allclose(maxidx_f_cpu, (0,5,10,15))
    assert np.allclose(maxidx_t_cpu, (1,0,1,0))

    # Test cupy
    maxval_gpu, maxidx_f_gpu, maxidx_t_gpu = find_max_cp(a, K)
    print(maxval_gpu, maxidx_f_gpu, maxidx_t_gpu)

    assert np.allclose(maxval_gpu, (1,2,3,4))
    assert np.allclose(maxidx_f_gpu, (0,5,10,15))
    assert np.allclose(maxidx_t_gpu, (1,0,1,0))

    # Test peak_kernel
    pf = PeakFinderMan()
    pf.init(N_chan=16, N_time=2, K=4)
    print(pf.info())
    maxval_gpu, maxidx_f_gpu, maxidx_t_gpu = pf.find_peaks(a_gpu)

    print(maxval_gpu, maxidx_f_gpu, maxidx_t_gpu)

    assert np.allclose(maxval_gpu, (1,2,3,4))
    assert np.allclose(maxidx_f_gpu, (0,5,10,15))
    assert np.allclose(maxidx_t_gpu, (1,0,1,0))

    ## Now test with larger array
    b = np.zeros((2, 2**20), dtype='float32')
    b[0, :-10:10]  = np.arange(1, b.shape[1] // 10 * 2, 2)
    b[1, 5:-10:10] = np.arange(1, b.shape[1] // 10 * 2, 2) + 1
    b_gpu = cp.asarray(b)

    K = 4
    pf = PeakFinderMan()
    pf.init(N_chan=b.shape[1], N_time=b.shape[0], K=K)
    print(pf.info())
    maxval_gpu, maxidx_f_gpu, maxidx_t_gpu = pf.find_peaks(b_gpu, return_space='cpu')

    maxval_cpu, maxidx_f_cpu, maxidx_t_cpu = find_max_np(b, K)

    print(maxval_gpu.shape, maxval_cpu.shape)
    #print(maxval_gpu[:100])
    #print(maxval_cpu[:100])
    print("freq idx")
    print(maxidx_f_gpu[:104])
    print(maxidx_f_cpu[:104])

    assert np.allclose(maxval_cpu, maxval_gpu)
    assert np.allclose(maxidx_f_cpu, maxidx_f_gpu)
    assert np.allclose(maxidx_t_cpu, maxidx_t_gpu)

def test_resize():
    
    N_timesteps = (2, 16, 32, 59, 4, 32)
    N_channels  = (2**18, 2**19, 2**20, 2**19)
    N_iter      = 3
    N_pol       = 1
    threshold   = 10

    for ii in range(N_iter):
        for N_time in N_timesteps:
            for N_chan in N_channels:
                print(f"({ii+1}/{N_iter}) Data shape: ({N_time}, {N_pol}, {N_chan})")

                b = np.zeros(N_time *  N_chan, dtype='float32').reshape((N_time, N_pol, N_chan))

                b[N_time - 1, 0, N_chan // 2 + 1] = 100
                b[N_time - 1, 0, N_chan // 2 - 1000] = 50
                #print(b.shape)
                b_gpu = cp.asarray(b)
                K = 64
                pf = PeakFinderMan()
                pf.init(N_chan=b_gpu.shape[2], N_time=b_gpu.shape[0], K=K)
                maxval_gpu, maxidx_f_gpu, maxidx_t_gpu = pf.hitsearch(b_gpu, threshold=10, min_spacing=100, return_space='cpu')
                maxval_cpu, maxidx_f_cpu, maxidx_t_cpu = cp.asnumpy(maxval_gpu),  cp.asnumpy(maxidx_f_gpu), cp.asnumpy(maxidx_t_gpu)


def test_hitsearch():
    v = from_h5(voyager_h5)
    vs = v.sel({'frequency': slice(0, 2**20)})
    vs.data = cp.asarray(vs.data)
    vs = normalize(vs, poly_fit=5)

    pf = PeakFinderMan()
    pf.init(N_chan=vs.frequency.n_step, N_time=vs.time.n_step, K=32)
    mv, f_idx, t_idx = pf.hitsearch(vs.data, threshold=3, min_spacing=100)
    print(mv, f_idx, t_idx)

    # Test manual peak_find
    peak_find(vs.data, threshold=3, min_spacing=100, mm=pf)
    peak_find(vs.data, threshold=3, min_spacing=100)
    print(pf.info())


def test_peak_finder_nms_and_nan_handling():
    from hyperseti.kernels.peak_finder import filter_adjacent_hits

    vals = cp.asarray([25.0, 20.0, 30.0], dtype=cp.float32)
    f_idx = cp.asarray([7, 8, 16], dtype=cp.int32)
    t_idx = cp.asarray([0, 0, 0], dtype=cp.int32)
    hv, hf, ht = filter_adjacent_hits(vals, f_idx, t_idx, min_spacing=15.0)
    assert cp.asnumpy(hf).tolist() == [16]
    assert cp.asnumpy(hv).tolist() == [30.0]

    hv_tie, hf_tie, _ = filter_adjacent_hits(
        cp.asarray([20.0, 20.0], dtype=cp.float32),
        cp.asarray([10, 15], dtype=cp.int32),
        cp.asarray([0, 0], dtype=cp.int32),
        min_spacing=10.0,
    )
    assert cp.asnumpy(hf_tie).tolist() == [10]

    arr = np.zeros((4, 1, 16), dtype="float32")
    arr[0, 0, 2] = np.nan
    arr[2, 0, 2] = 42.0
    arr[0, 0, 8] = np.nan
    arr[1, 0, 10] = 17.0
    pf = PeakFinderMan()
    pf.init(N_chan=16, N_time=4, K=4)
    assert "Grid:" in pf.info() and "None" not in pf.info()
    mv, mf, mt = pf.find_peaks(cp.asarray(arr))
    assert np.isclose(mv[0], 42.0) and mf[0] == 2 and mt[0] == 2
    assert np.isclose(mv[2], 17.0) and mf[2] == 10 and mt[2] == 1


def test_bug11_peak_finder_greedy_nms_chain():
    from hyperseti.kernels.peak_finder import filter_adjacent_hits

    vals = cp.asarray([15.0, 25.0, 40.0], dtype=cp.float32)
    f = cp.asarray([10, 18, 26], dtype=cp.int32)
    t = cp.asarray([0, 1, 2], dtype=cp.int32)
    v_out, f_out, _ = filter_adjacent_hits(vals, f, t, min_spacing=10.0)
    assert cp.asnumpy(f_out).tolist() == [10, 26]
    assert cp.asnumpy(v_out).tolist() == [15.0, 40.0]


if __name__ == "__main__":
     #test_peak_kernel()
     test_hitsearch()
     #test_resize()