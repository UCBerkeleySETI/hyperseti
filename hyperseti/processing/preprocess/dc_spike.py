"""Removal of the DC spike at the centre of each coarse channel (``preprocess.dc_spike``)."""
from __future__ import annotations

import numpy as np

from ...core.data_array import DataArray
from ...observation.coarse_channel import get_nfpc, gulp_channel_offset
from ...utils.extent import get_signal_extent
from ...utils.gpu import to_numpy
from ...utils.log import get_logger

logger = get_logger('hyperseti.blanking')


def remove_dc_spike(data_array: DataArray, n_chan: int | str = 'auto', n_avg: int = 4,
                    padding: int = 2, threshold: float = 3.0, max_extent: int = 128,
                    nfpc: int | None = None, dc_bin: int | None = None) -> DataArray:
    """Replace the DC spike at the centre of each coarse channel.

    FFT-based fine channelisation (e.g. rawspec) leaves a spike in the centre bin of
    every coarse channel, which can leak into neighbouring bins. When ``n_chan`` is
    ``'auto'`` (the default), leakage around each DC bin is measured on the locally
    MAD-normalized time-averaged profile using ``get_signal_extent`` (scanning outward
    until the first channel at or below ``threshold``), and ``padding`` channels are
    added on each side. When ``n_chan`` is an integer, exactly ``n_chan`` bins centred
    on ``dc_bin`` are replaced. Replaced bins are filled, separately for each timestep
    and beam, with the mean of ``n_avg`` neighbouring bins on either side.

    Args:
        data_array (DataArray): Data, possibly a gulp sliced from a larger array.
            Modified in place.
        n_chan (int | str): Number of bins to replace around each DC bin, or ``'auto'``
            to measure leakage extent adaptively per coarse channel.
        n_avg (int): Number of neighbouring bins on each side to average (truncated
            at the array edges).
        padding (int): Extra channels added on each side of the measured DC leakage
            extent when ``n_chan`` is ``'auto'``.
        threshold (float): Local S/N threshold (MAD units) used to measure DC leakage
            when ``n_chan`` is ``'auto'``.
        max_extent (int): Maximum channels scanned on each side of the DC bin when
            measuring leakage.
        nfpc (int): Fine channels per coarse channel. ``None`` means inferred with
            ``get_nfpc``; if that also fails, a warning is logged and the data are
            returned unchanged.
        dc_bin (int): Offset of the DC bin within each coarse channel. ``None`` means
            chosen automatically as ``nfpc // 2`` (or ``nfpc - 1 - nfpc // 2`` on
            frequency-flipped ``foff > 0`` files when power peaks there).

    Returns:
        DataArray: ``data_array``, with DC bins replaced.
    """
    if nfpc is None:
        nfpc = get_nfpc(data_array)
    if nfpc is None:
        logger.warning("remove_dc_spike: fine channels per coarse channel unknown "
                       "(set 'nfpc' in the file header or pass nfpc); skipping")
        return data_array

    d = data_array.data
    n_total = d.shape[-1]
    offset = gulp_channel_offset(data_array)
    adaptive = (n_chan == 'auto' or n_chan is None)
    padding = int(padding)
    half = (max_extent + padding) if adaptive else (int(n_chan) // 2)

    if dc_bin is None:
        dc_fwd = nfpc // 2
        dc_rev = nfpc - 1 - dc_fwd
        dc_off = dc_fwd
        foff = float(data_array.frequency.step.to('Hz').value)
        if foff > 0 and dc_rev != dc_fwd and dc_rev >= 0:
            k_start = (offset // nfpc) * nfpc
            fwd_sum, rev_sum, n_chk = 0.0, 0.0, 0
            for base in range(k_start, offset + n_total, nfpc):
                lf = base + dc_fwd - offset
                lr = base + dc_rev - offset
                if 0 <= lf < n_total and 0 <= lr < n_total:
                    fwd_sum += float(d[..., lf].mean())
                    rev_sum += float(d[..., lr].mean())
                    n_chk += 1
            if n_chk > 0 and rev_sum > 1.5 * fwd_sum:
                dc_off = dc_rev
    else:
        dc_off = int(dc_bin)

    bg_half = max(256, 4 * int(max_extent))
    first_dc = max(0, (offset - half) // nfpc) * nfpc + dc_off
    for dc_abs in range(first_dc, offset + n_total + half, nfpc):
        dc = dc_abs - offset
        if adaptive:
            if not (0 <= dc < n_total):
                continue
            w_lo = max(0, dc - bg_half)
            w_hi = min(n_total, dc + bg_half + 1)
            prof = np.asarray(to_numpy(d[..., w_lo:w_hi].mean(axis=(0, 1))), dtype=np.float64)
            med = float(np.median(prof))
            mad = float(np.median(np.abs(prof - med))) * 1.4826
            c = dc - w_lo
            if mad > 0.0 and (prof[c] - med) / mad > threshold:
                snr_prof = (prof - med) / mad
                edge_l, edge_u = get_signal_extent(
                    snr_prof[None, None, :], 0, 0, c,
                    threshold=threshold, max_extent=max_extent,
                )
                # edge_l is the first channel <= threshold on the left (unless scan hit boundary)
                above_l = edge_l + 1 if (c + edge_l >= 0 and snr_prof[c + edge_l] <= threshold) else edge_l
                lo = dc + above_l - padding
                hi = dc + edge_u + padding
            else:
                lo = dc - padding
                hi = dc + 1 + padding
        else:
            lo, hi = dc - half, dc - half + int(n_chan)
        if hi <= 0 or lo >= n_total:
            continue
        nb_lo = d[..., max(lo - n_avg, 0):max(lo, 0)]
        nb_hi = d[..., min(hi, n_total):min(hi + n_avg, n_total)]
        n_nb = nb_lo.shape[-1] + nb_hi.shape[-1]
        if n_nb == 0:
            continue
        fill = (nb_lo.sum(axis=-1) + nb_hi.sum(axis=-1)) / n_nb
        d[..., max(lo, 0):min(hi, n_total)] = fill[..., None]
    return data_array
