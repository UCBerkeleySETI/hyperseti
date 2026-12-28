"""Output files (``output`` in the config): choosing the type and writing hits, stamps and hit databases."""
from __future__ import annotations

from .write import HIT_DATABASE_TYPES, stamps_filename, write_hit_output

__all__ = [
    'HIT_DATABASE_TYPES', 'stamps_filename', 'write_hit_output',
]
