"""Channel mask helpers."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import cupy as cp


def pad_flags(mask: np.ndarray | cp.ndarray, padding: int) -> np.ndarray | cp.ndarray:
    """Extend every flagged channel by ``padding`` channels on each side (along the last axis).

    Args:
        mask (np.ndarray or cp.ndarray): Boolean mask, channels along the last axis.
        padding (int): Channels added to each side (0 returns the mask unchanged).

    Returns:
        Boolean mask of the same shape and backend.
    """
    n_chan = mask.shape[-1]
    if padding <= 0 or n_chan <= 1:
        return mask
    # Shifts of the original mask, ORed into a copy (no overlapping in-place slices on the GPU)
    padded = mask.copy()
    for shift in range(1, min(int(padding), n_chan - 1) + 1):
        padded[..., shift:] |= mask[..., :-shift]
        padded[..., :-shift] |= mask[..., shift:]
    return padded
