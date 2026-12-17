import cupy as cp


class KernelManager(object):
    """Class for managing CuPy RawKernels and allocated workspace memory.

    Base class provides:
        info() - return formatted information about memory usage and CUDA block/grid size

    Subclasses must implement:
        init() - (re)initialize kernel by allocating workspace memory and determining block/grid size
        execute() - execute the kernel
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

    def init(self):
        """Allocate workspace arrays and configure self._grid / self._block."""
        raise NotImplementedError

    def execute(self):
        """Execute the managed kernel."""
        raise NotImplementedError

    def __del__(self):
        """Release workspace buffer references so CuPy's pool can reuse them."""
        try:
            self.workspace.clear()
        except AttributeError:
            pass
