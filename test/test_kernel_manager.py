from hyperseti.kernels.kernel_manager import KernelManager
from hyperseti.kernels.smear_corr import SmearCorrMan


def test_kernel_manager():
    dd_shape = (2049, 1, 4096)
    with SmearCorrMan() as sc:
        sc.init(*dd_shape)
        assert sc.nbytes > 0
        print(sc.info())
    assert sc.nbytes == 0
    assert sc.workspace == {}


def test_kernel_manager_info_and_pool_safety():
    import cupy as cp
    from hyperseti.kernels.dedoppler import DedopplerMan

    pool = cp.get_default_memory_pool()
    unrelated = cp.empty(1024 * 1024, dtype=cp.float32)
    del unrelated
    cached_before = pool.total_bytes()
    assert cached_before > 0

    mm = DedopplerMan()
    mm.init(8, 1, 256, 4)
    info = mm.info()
    assert "DedopplerMan workspace" in info
    assert "Grid:" in info and "Block:" in info
    assert "None" not in info
    del mm
    assert pool.total_bytes() >= cached_before


if __name__ == "__main__":
    test_kernel_manager()
