"""Telescope names and sigproc telescope IDs."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Sigproc telescope_id values (sigproc aliases.c), plus common names
TELESCOPE_IDS = {
    'fake': 0, 'arecibo': 1, 'ooty': 2, 'nancay': 3, 'parkes': 4, 'jodrell': 5,
    'gbt': 6, 'greenbank': 6, 'gmrt': 7, 'effelsberg': 8, 'ata': 9, 'srt': 10,
    'lofar': 11, 'vla': 12, 'meerkat': 64,
}


def telescope_id(name_or_id: str | int | float | None) -> int | None:
    """ Convert a telescope name (e.g. 'GBT') or sigproc ID to a sigproc telescope ID

    Args:
        name_or_id (str, int, float or None): telescope name (case, spaces, '_' and '-'
            are ignored; see TELESCOPE_IDS), or a sigproc ID as an integer, a whole float
            (6.0) or a string of digits ('6').

    Returns:
        int or None: sigproc telescope ID, or None if name_or_id is None.

    Raises:
        ValueError: if the name is not in TELESCOPE_IDS, or a float is not whole.
    """
    if name_or_id is None or isinstance(name_or_id, bool):
        return None
    if isinstance(name_or_id, (int, np.integer)):
        return int(name_or_id)
    if isinstance(name_or_id, (float, np.floating)) and float(name_or_id).is_integer():
        return int(name_or_id)
    if isinstance(name_or_id, str) and name_or_id.strip().isdecimal():
        return int(name_or_id)
    key = str(name_or_id).lower().replace(' ', '').replace('_', '').replace('-', '')
    if key not in TELESCOPE_IDS:
        raise ValueError(f"Unknown telescope '{name_or_id}'. Known: {sorted(TELESCOPE_IDS)}")
    return TELESCOPE_IDS[key]


def check_telescope(tel) -> None:
    """ Check a telescope name, sigproc ID, or list of these

    Args:
        tel (str, int, list, tuple or None): telescope(s) as given in a rule set, a carrier
            catalog or the config. None is allowed.

    Raises:
        ValueError: If a name is not in TELESCOPE_IDS.
    """
    for t in tel if isinstance(tel, (list, tuple)) else [tel]:
        _parse_tel_id(t)


def _parse_tel_id(t) -> int | None:
    """Parse a telescope name or sigproc ID into an int ID, or None if missing (None, NaN or blank)."""
    if t is None or pd.isna(t) or (isinstance(t, str) and not t.strip()):
        return None
    return telescope_id(t)


def extract_tel_ids(hits: pd.DataFrame, telescope, n: int) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Extract per-hit integer telescope IDs, validity mask, and first valid ID."""
    if telescope is not None:
        tid = _parse_tel_id(telescope)
        if tid is None:
            return np.full(n, -1, dtype='int64'), np.zeros(n, dtype=bool), None
        return np.full(n, tid, dtype='int64'), np.ones(n, dtype=bool), tid

    if 'telescope_id' in hits.columns:
        col = hits['telescope_id']
        if pd.api.types.is_integer_dtype(col.dtype) and not col.isna().any():
            tel_ids_arr = col.to_numpy(dtype='int64')
            tel_valid = np.ones(n, dtype=bool)
            first_tid = int(tel_ids_arr[0]) if n > 0 else None
            return tel_ids_arr, tel_valid, first_tid

        tel_ids_arr = np.full(n, -1, dtype='int64')
        tel_valid = np.zeros(n, dtype=bool)
        cache = {}
        raw = col.to_numpy()
        for idx in range(n):
            val = raw[idx]
            try:
                if val in cache:
                    parsed = cache[val]
                else:
                    parsed = _parse_tel_id(val)
                    cache[val] = parsed
            except TypeError:
                parsed = _parse_tel_id(val)
            if parsed is not None:
                tel_ids_arr[idx] = parsed
                tel_valid[idx] = True
        valid_idx = np.flatnonzero(tel_valid)
        first_tid = int(tel_ids_arr[valid_idx[0]]) if valid_idx.size else None
        return tel_ids_arr, tel_valid, first_tid

    return np.full(n, -1, dtype='int64'), np.zeros(n, dtype=bool), None


def applies_mask(tel, tel_ids_arr: np.ndarray, tel_valid: np.ndarray, n: int) -> np.ndarray:
    """Boolean mask of hits whose telescope matches ``tel``."""
    if tel is None:
        return np.ones(n, dtype=bool)
    tels = tel if isinstance(tel, (list, tuple)) else [tel]
    allowed = [parsed for t in tels if (parsed := _parse_tel_id(t)) is not None]
    if not allowed:
        return np.zeros(n, dtype=bool)
    return tel_valid & np.isin(tel_ids_arr, allowed)


_extract_tel_ids = extract_tel_ids
_applies_mask = applies_mask
