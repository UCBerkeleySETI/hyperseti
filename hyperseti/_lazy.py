""" Lazy imports for heavy optional dependencies

matplotlib.pyplot and scikit-learn take about 1.2 s to import together, and a search
(find_et, findET) needs neither. LazyModule defers the import to first attribute access,
so `import hyperseti` and the search path stay fast.
"""
import importlib


class LazyModule:
    """Module proxy that imports `name` on first attribute access."""

    def __init__(self, name: str):
        self._name = name
        self._module = None

    def _load(self):
        if self._module is None:
            self._module = importlib.import_module(self._name)
        return self._module

    def __getattr__(self, attr):
        return getattr(self._load(), attr)

    def __repr__(self) -> str:
        state = 'loaded' if self._module is not None else 'not loaded'
        return f"<LazyModule {self._name} ({state})>"


pyplot = LazyModule('matplotlib.pyplot')
