""" Lazy imports for heavy optional dependencies

matplotlib.pyplot and scikit-learn take about 1.2 s to import together, and a search
(find_et, findET) needs neither. LazyModule defers the import to first attribute access,
so `import hyperseti` and the search path stay fast.
"""
import importlib


class LazyModule:
    """Module proxy that imports `name` on first attribute access."""

    def __init__(self, name: str) -> None:
        """Record the module name; nothing is imported until first attribute access.

        Args:
            name (str): Dotted module name to import, e.g. ``'matplotlib.pyplot'``.
        """
        self._name = name
        self._module = None

    def _load(self):
        """Import the module on first call and return it (cached afterwards)."""
        if self._module is None:
            self._module = importlib.import_module(self._name)
        return self._module

    def __getattr__(self, attr: str):
        """Forward attribute lookups to the real module, importing it if needed."""
        return getattr(self._load(), attr)

    def __repr__(self) -> str:
        state = 'loaded' if self._module is not None else 'not loaded'
        return f"<LazyModule {self._name} ({state})>"


pyplot = LazyModule('matplotlib.pyplot')
