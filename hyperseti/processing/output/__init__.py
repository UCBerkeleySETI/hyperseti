"""Output files (``output`` in the config): choosing the type and writing hits, stamps and hit databases."""
from __future__ import annotations

from .observations import check_existing_obs, check_unique_names, obs_id, store_hits
from .write import (HIT_DATABASE_TYPES, beside_output, check_new_observation, observation_name, output_type,
                    stamps_filename, write_hit_output)

__all__ = [
    'HIT_DATABASE_TYPES', 'beside_output', 'check_existing_obs', 'check_new_observation', 'check_unique_names',
    'obs_id', 'observation_name', 'output_type', 'stamps_filename', 'store_hits', 'write_hit_output',
]
