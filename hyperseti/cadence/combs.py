"""Collapsing of frequency combs, shared by the event search methods."""
from __future__ import annotations

import numpy as np
import pandas as pd


class _CollapsedCombs:
    """Tooth positions of the frequency combs in a scan's (or beam's) hit table.

    ``hitsearch.comb_blanking`` keeps one hit per comb, so the other teeth are missing from
    the hit table. They are rebuilt here from the comb_* columns as f_start + k * spacing,
    for the whole numbers k that cover comb_f_min to comb_f_max. Dense packs without a
    regular spacing (NaN ``comb_spacing_hz``) cannot be rebuilt and are left out.
    """

    COLUMNS = ('comb_n_teeth', 'comb_spacing_hz', 'comb_f_min', 'comb_f_max')

    def __init__(self, hits: pd.DataFrame) -> None:
        """Collect the regularly spaced combs in hits.

        Args:
            hits (pd.DataFrame): hit table; without comb_* columns there are no combs.
        """
        if all(c in hits.columns for c in self.COLUMNS):
            is_comb = (hits['comb_n_teeth'] > 1) & (hits['comb_spacing_hz'] > 0)
            hits = hits[is_comb]
        else:
            hits = hits.iloc[:0]
        self.rows = hits
        if len(hits) == 0:
            return
        f_start = hits['f_start'].to_numpy(dtype='float64')
        self.spacing_hz = hits['comb_spacing_hz'].to_numpy(dtype='float64')
        # Tooth numbers of the lowest and highest teeth, relative to the hit that was kept
        self.k_min = np.round((hits['comb_f_min'].to_numpy(dtype='float64') - f_start) * 1e6 / self.spacing_hz)
        self.k_max = np.round((hits['comb_f_max'].to_numpy(dtype='float64') - f_start) * 1e6 / self.spacing_hz)

    def __len__(self) -> int:
        """Number of combs."""
        return len(self.rows)

    def any_tooth_overlaps(self, q_lo: int, q_hi: int, foff_hz: float) -> bool:
        """True if the drift interval of any comb tooth overlaps channels [q_lo, q_hi].

        Args:
            q_lo (int): lowest channel of the query range (inclusive).
            q_hi (int): highest channel of the query range (inclusive).
            foff_hz (float): channel width (Hz); negative if frequency falls with channel.

        Returns:
            bool: True if a tooth overlaps the range.
        """
        if len(self) == 0:
            return False
        i0 = self.rows['_i0'].to_numpy(dtype='float64')
        i1 = self.rows['_i1'].to_numpy(dtype='float64')
        spacing_ch = self.spacing_hz / abs(foff_hz)
        # Number the teeth by rising channel, which is falling frequency if foff < 0
        first, last = (self.k_min, self.k_max) if foff_hz > 0 else (-self.k_max, -self.k_min)
        first = np.maximum(first, np.ceil((q_lo - np.maximum(i0, i1)) / spacing_ch))
        last = np.minimum(last, np.floor((q_hi - np.minimum(i0, i1)) / spacing_ch))
        return bool((first <= last).any())
