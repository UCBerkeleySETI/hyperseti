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


if __name__ == "__main__":
    test_kernel_manager()
