"""Pure-NumPy cutout normalization reproducing pipeline gulp statistics."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .bandpass import moving_average_bandpass, moving_median_bandpass_cpu
from .gpu import to_numpy
from .stats import MAD_TO_STD

if TYPE_CHECKING:
    import pandas as pd

    from ..core.data_array import DataArray


def normalize_cutout(
    cutout_data: np.ndarray,
    hit: pd.Series,
    chan0: int,
    chanX: int,
    gulp_chan0: int,
    beam_start: int = 0,
    full_data_array: DataArray | None = None,
    fallback_stamp_stats: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray] | None, str]:
    """Normalize a cutout ``(time, beam, chan)`` using the pipeline's hit-row parameters.

    Supports both moving-average/median bandpass searches (recomputing the bandpass over the
    cutout widened by ``bandpass_window`` inside the hit's gulp when ``full_data_array``
    is supplied, then applying ``b{b}_bp_centre`` / ``b{b}_bp_spread``) and
    polynomial/constant gulp statistics (``b{b}_gulp_mean``, ``b{b}_gulp_std``,
    ``b{b}_gulp_poly_c*``). Also returns ``{'level': ..., 'scale': ...}`` matching
    ``normalize()`` so downstream DDSK computations can reconstruct raw power.

    Args:
        cutout_data (np.ndarray): Raw cutout array of shape ``(n_time, n_beam, n_chan)``.
        hit (pd.Series): Hit row with pipeline normalisation metadata columns.
        chan0 (int): Local start channel of the cutout in ``full_data_array`` (or 0).
        chanX (int): Local stop channel of the cutout in ``full_data_array`` (or ``n_chan``).
        gulp_chan0 (int): Cutout start channel relative to the hit's gulp.
        beam_start (int): First beam index in ``cutout_data`` (0 when all beams are cut out).
        full_data_array (DataArray or None): Backing DataArray used to widen moving-average
            bandpass cutouts to avoid edge bias.
        fallback_stamp_stats (bool): If True, fall back to per-stamp median / ``1.4826 * MAD``
            for beams lacking stored gulp statistics.

    Returns:
        tuple[np.ndarray, dict | None, str]: ``(normalized_float32, preprocess_dict, method)``
        where ``method`` is ``'gulp'``, ``'stamp'``, ``'gulp+stamp'``, or ``'none'``.
    """
    import pandas as pd

    raw = np.asarray(cutout_data, dtype='float32')
    _, n_beam, n_chan = raw.shape
    out = np.empty_like(raw, dtype='float32')
    level = np.zeros((n_beam, n_chan), dtype='float32')
    scale = np.ones((n_beam, n_chan), dtype='float32')

    hit_beam = int(hit['beam_idx']) if ('beam_idx' in hit.index and pd.notna(hit['beam_idx'])) else beam_start
    spread_key = f'b{hit_beam}_bp_spread'
    if (
        spread_key in hit.index
        and pd.notna(hit[spread_key])
        and 'bandpass_window' in hit.index
        and pd.notna(hit['bandpass_window'])
    ):
        window = int(hit['bandpass_window'])
        gulp_start = chan0 - gulp_chan0
        if 'gulp_size' in hit.index and pd.notna(hit['gulp_size']):
            gulp_size = int(hit['gulp_size'])
        elif full_data_array is not None:
            gulp_size = full_data_array.shape[2]
        else:
            gulp_size = n_chan

        if full_data_array is not None:
            g_lo, g_hi = gulp_start, gulp_start + gulp_size
            w0 = max(chan0 - window, min(g_lo, chan0), 0)
            w1 = min(chanX + window, max(g_hi, chanX), full_data_array.shape[2])
            wide = to_numpy(
                full_data_array.sel({'frequency': slice(w0, w1)}, space='cpu').data
            )[:, beam_start:beam_start + n_beam, :].astype('float32', copy=False)
        else:
            w0 = chan0
            wide = raw

        c_lo_rel = chan0 - w0
        c_hi_rel = chanX - w0
        bp_mode = str(hit['bandpass']) if ('bandpass' in hit.index and pd.notna(hit['bandpass'])) else 'moving_average'
        bp_fn = moving_median_bandpass_cpu if bp_mode == 'moving_median' else moving_average_bandpass
        for jj in range(n_beam):
            b = beam_start + jj
            spec = wide[:, jj].mean(axis=0)
            bp = bp_fn(spec, int(min(max(window, 3), max(len(spec), 1))))
            pos = bp > 0
            fill_bp = np.nanmedian(bp[pos]) if np.any(pos) else 1.0
            bp = np.where(pos, bp, fill_bp).astype('float32')

            ckey, skey = f'b{b}_bp_centre', f'b{b}_bp_spread'
            if (
                ckey not in hit.index
                or pd.isna(hit[ckey])
                or skey not in hit.index
                or pd.isna(hit[skey])
            ):
                ckey, skey = f'b{hit_beam}_bp_centre', f'b{hit_beam}_bp_spread'
            centre = np.float32(hit[ckey]) if (ckey in hit.index and pd.notna(hit[ckey])) else np.float32(0.0)
            spread = np.float32(hit[skey]) if (skey in hit.index and pd.notna(hit[skey])) else np.float32(1.0)
            if not np.isfinite(spread) or spread == 0:
                spread = np.float32(1.0)

            bp_slice = bp[c_lo_rel:c_hi_rel]
            out[:, jj] = (wide[:, jj, c_lo_rel:c_hi_rel] / bp_slice[None, :] - 1.0 - centre) / spread
            level[jj] = bp_slice * (np.float32(1.0) + centre)
            scale[jj] = bp_slice * spread
        return out, {'level': level, 'scale': scale}, 'gulp'

    n_poly = int(hit['n_poly']) if ('n_poly' in hit.index and pd.notna(hit['n_poly'])) else 0
    xs = np.arange(gulp_chan0, gulp_chan0 + n_chan, dtype='float64')
    if 'gulp_size' in hit.index and pd.notna(hit['gulp_size']) and int(hit['gulp_size']) > 0:
        xs = np.clip(xs, 0.0, float(int(hit['gulp_size']) - 1))
    else:
        xs = np.maximum(xs, 0.0)

    methods: set[str] = set()
    for jj in range(n_beam):
        b = beam_start + jj
        mean_key = f'b{b}_gulp_mean'
        std_key = f'b{b}_gulp_std'
        if (
            mean_key in hit.index
            and std_key in hit.index
            and pd.notna(hit[mean_key])
            and pd.notna(hit[std_key])
        ):
            poly_keys = [f'b{b}_gulp_poly_c{pc}' for pc in range(n_poly + 1)]
            if n_poly >= 1 and all(k in hit.index and pd.notna(hit[k]) for k in poly_keys):
                coeffs = np.array([float(hit[k]) for k in poly_keys], dtype='float64')
                pfit = np.poly1d(coeffs)(xs).astype('float32')
            else:
                pfit = np.zeros(n_chan, dtype='float32')
            g_mean = np.float32(hit[mean_key])
            g_std = np.float32(hit[std_key])
            if not np.isfinite(g_std) or g_std == 0:
                g_std = np.float32(1.0)
            out[:, jj] = (raw[:, jj] - pfit - g_mean) / g_std
            level[jj] = pfit + g_mean
            scale[jj] = g_std
            methods.add('gulp')
        elif fallback_stamp_stats:
            med = np.float32(np.median(raw[:, jj]))
            mad = np.float32(MAD_TO_STD * np.median(np.abs(raw[:, jj] - med)))
            if not np.isfinite(mad) or mad == 0:
                mad = np.float32(1.0)
            out[:, jj] = (raw[:, jj] - med) / mad
            level[jj] = med
            scale[jj] = mad
            methods.add('stamp')
        else:
            out[:, jj] = raw[:, jj]
            level[jj] = 0.0
            scale[jj] = 1.0

    if not methods:
        return out, None, 'none'
    return out, {'level': level, 'scale': scale}, '+'.join(sorted(methods))
