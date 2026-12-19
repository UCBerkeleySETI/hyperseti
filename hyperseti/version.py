import importlib.metadata

try:
    HYPERSETI_VERSION = importlib.metadata.version("hyperseti")
except importlib.metadata.PackageNotFoundError:  # pragma: no cover
    HYPERSETI_VERSION = "0.0.0+unknown"
