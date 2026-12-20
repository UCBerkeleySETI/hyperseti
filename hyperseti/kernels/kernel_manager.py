from abc import ABC, abstractmethod

import cupy as cp


class KernelManager(ABC):
    """Abstract base for managers of CuPy RawKernels and their GPU workspace memory.

    A manager owns the kernel launch geometry and any reusable output buffers, so a
    pipeline that processes many same-shaped gulps allocates once. Contract:

    * ``init(*shape, **options)``: (re)allocate workspace and set ``self._grid`` /
      ``self._block``. Must be cheap when called again with the same shape.
    * ``execute(*inputs, ...)``: launch the kernel(s); returns arrays that may alias
      ``self.workspace`` (valid until the next ``execute()``).

    The base class provides ``info()`` (memory and launch geometry), ``grid`` / ``block``
    properties, ``nbytes`` and ``free()``. Each stage has a fixed input/output shape
    contract documented on its ``init()``, which is what a port to another framework
    (e.g. a CyberEther block) needs to reproduce.
    """

    def __init__(self, name: str):
        self.workspace = {}
        self.name = name
        self._grid = None
        self._block = None

    def __repr__(self):
        return f"<KernelManager: {self.name}>"

    def info(self) -> str:
        """Return information about workspace memory usage and CUDA grid/block dimensions."""
        lines = [f"--- {self.name} workspace ---"]
        mem_usage = 0
        for k, v in self.workspace.items():
            if v is not None:
                lines.append(f"{k}: \t {v.nbytes // 2**20} MiB shape: {v.shape}")
                mem_usage += v.nbytes
        lines.append(f"Total: \t {mem_usage // 2**20} MiB")
        lines.append(f"--- {self.name} grid dimensions ---")
        lines.append(f"Grid:  \t {self._grid}")
        lines.append(f"Block: \t {self._block}")
        return "\n".join(lines) + "\n"

    @property
    def grid(self):
        """CUDA grid dimensions of the last init()."""
        return self._grid

    @property
    def block(self):
        """CUDA block dimensions of the last init()."""
        return self._block

    @property
    def nbytes(self) -> int:
        """Total workspace memory in bytes."""
        return int(sum(v.nbytes for v in self.workspace.values() if v is not None))

    def free(self):
        """Drop workspace buffers (CuPy's pool can then reuse the memory)."""
        self.workspace.clear()

    @abstractmethod
    def init(self, *args, **kwargs):
        """Allocate workspace arrays and configure self._grid / self._block."""

    @abstractmethod
    def execute(self, *args, **kwargs):
        """Execute the managed kernel."""

    def __del__(self):
        """Release workspace buffer references so CuPy's pool can reuse them."""
        try:
            self.workspace.clear()
        except AttributeError:
            pass
