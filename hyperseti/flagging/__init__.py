""" Data-driven RFI flagging methods (``preprocess.flagging`` in the pipeline config)

Each method in ``FLAGGING_METHODS`` takes a DataArray and the options of its config block
(``preprocess.flagging.<method>``) and returns a boolean channel mask, True where a channel
is flagged: shape (N_channel,) for one beam or (N_beam, N_channel), on the data's backend
(NumPy or CuPy). The pipeline ORs the masks of the selected methods and then applies
``padding`` once, with ``pad_flags``.

To add a method: register it here, add a block under ``methods`` of
``preprocess.flagging`` in ``config_schema.yml`` and in ``DEFAULT_CONFIG``, and add the
name to the ``allowed`` values of ``method``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from ..kurtosis import sk_flag as _sk_flag
from .iqrm import iqrm
from .sumthreshold import sumthreshold

if TYPE_CHECKING:
    from ..data_array import DataArray


def sk(data_array: DataArray, **opts: Any):
    """Spectral kurtosis flags (``kurtosis.sk_flag`` without its own padding).

    Args:
        data_array (DataArray): Data with shape (N_timestep, N_beam, N_channel); needs
            N_timestep >= 2.
        **opts: ``n_sigma_upper``, ``n_sigma_lower``, ``flag_upper``, ``flag_lower``.

    Returns:
        Boolean channel mask (True = flagged).
    """
    return _sk_flag(data_array, pad_mask=False, **opts)


FLAGGING_METHODS: dict[str, Callable[..., Any]] = {
    'sk': sk,
    'iqrm': iqrm,
    'sumthreshold': sumthreshold,
}

# Methods that need at least 2 time steps (the pipeline skips them for single spectra)
NEEDS_TIME_STEPS = frozenset({'sk', 'iqrm'})


def pad_flags(mask, padding: int):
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


__all__ = ['FLAGGING_METHODS', 'NEEDS_TIME_STEPS', 'iqrm', 'pad_flags', 'sk', 'sumthreshold']
