"""Correction for signals that drift through several channels within one time step."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ...core.data_array import DataArray
from ...utils.filter import apply_boxcar
from ...utils.gpu import require_cupy
from ...utils.log import get_logger

logger = get_logger('hyperseti.dedoppler')

if TYPE_CHECKING:
    from ...kernels.smear_corr import SmearCorrMan


def apply_boxcar_drift(data_array: DataArray) -> DataArray:
    """Apply boxcar filter to compensate for doppler smearing (reference implementation).

    The pipeline uses the SmearCorrMan kernel via apply_matched_filter(); this slower
    version is kept for tests and for comparison. Each drift row is filtered with a
    boxcar of its smearing width (see ``kernels.smear_corr.smearing_nchan``).

    Args:
        data_array (DataArray): Dedoppler array (drift_rate, beam_id, frequency) on the
            GPU, with ``integration_time`` and ``n_integration`` attrs. Modified in place.

    Returns:
        DataArray: ``data_array``, filtered.
    """
    cupy = require_cupy("apply_boxcar_drift")

    logger.debug("apply_boxcar_drift: Applying moving average based on drift rate.")
    from ...kernels.smear_corr import smearing_nchan
    n_smear = cupy.asarray(smearing_nchan(data_array))
    for boxcar_size in map(int, cupy.asnumpy(cupy.unique(n_smear))):
        idxs = cupy.where(n_smear == boxcar_size)
        logger.debug(f"boxcar_size: {boxcar_size}, dedopp idxs: {idxs}")
        if boxcar_size > 1:
            data_array.data[idxs] = apply_boxcar(
                data_array.data[idxs], boxcar_size=boxcar_size, axis=2, mode='gaussian'
            )
    return data_array


def apply_matched_filter(dedopp_array: DataArray, boxcar_size: int = 1, smear: bool = False,
                         mm_sc: SmearCorrMan | None = None) -> DataArray:
    """Filter a dedoppler plane along frequency for signal width and doppler smearing.

    Boxcar filtering along frequency commutes with the dedoppler shift-and-sum, so a
    signal-width boxcar applied to the dedoppler output gives the same result as one
    applied to the input, without rerunning the dedoppler for every width. The width
    boxcar (B channels) and the per-drift smearing boxcar (S channels) are applied as
    one filter, their convolution, normalised by sqrt(sum of squared weights) so that
    noise stays at unit variance and S/N stays calibrated (see boxcar_smear_sumsq).

    Args:
        dedopp_array (DataArray): Unfiltered dedoppler output (drift_rate, beam_id, frequency).
                                  It is not modified.
        boxcar_size (int): Signal-width boxcar in channels (1 = none).
        smear (bool): Apply the smearing correction.
        mm_sc (SmearCorrMan): Optional kernel manager (its workspace holds the output).

    Returns:
        DataArray: Filtered array. When boxcar_size <= 1 and smear is False this is
        dedopp_array itself.
    """
    boxcar_size = int(boxcar_size or 1)
    if boxcar_size <= 1 and not smear:
        return dedopp_array

    require_cupy("apply_matched_filter")
    from ...kernels.smear_corr import SmearCorrMan

    attrs = dict(dedopp_array.attrs)
    attrs['boxcar_size'] = boxcar_size
    attrs['smearing_corr'] = bool(smear)
    out = DataArray(
        dedopp_array.data, dedopp_array.dims, dedopp_array.scales, attrs,
        units=dedopp_array.units, slice_info=dedopp_array.slice_info,
        parent_shape=dedopp_array.parent_shape,
    )
    scman = mm_sc if isinstance(mm_sc, SmearCorrMan) else SmearCorrMan()
    scman.init(*dedopp_array.shape)
    return scman.execute(out, boxcar_size=boxcar_size, smear=smear)
