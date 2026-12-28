"""Dedoppler search with jetsum: every boxcar width combined with the smearing correction.

jetsum (https://github.com/telegraphic/jetsum) sums each drift trial, widened by its smearing,
with Efficient Summation of Arbitrary Masks (Gupta et al. 2024), and applies the running sums of
all boxcar widths to each trial while it is in shared memory. Only the best combination of drift
rate and width is kept for each channel, so the (drift, beam, frequency) plane is never stored.

This module turns hyperseti's settings into a jetsum search, and adds what jetsum does not do:
S/N that accounts for blanked samples and band edges, and the extent of each hit.

How the best combination is chosen
----------------------------------
A signal wider than every filter gains S/N with any widening of the filter, so the highest S/N
would put it at the highest drift rate, where smearing is widest. SmearCorrMan avoids this by
ranking the trials of each boxcar width by S/N per root smearing channel, S/N / sqrt(S). That
score cannot compare different boxcars: a wide boxcar at a low drift rate (S = 1) would beat
the correct narrow one of a smeared tone (S > 1), although its S/N is lower. Hence:

* One channel wide: trials above the threshold are ranked by S/N / sqrt(S), as in SmearCorrMan.
* All widths: the highest S/N gives the width. Only hits of the widest boxcar can come from
  signals wider than every filter; ``JetsumMan.refine`` ranks their trials by S/N / sqrt(S).

A boxcar search returns both results, which jetsum finds in one pass over the data. The best of
all widths alone would hide a narrow tone under wide interference, because only one combination
is kept per channel; the result for one channel finds it.
"""
from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, NamedTuple

import cupy as cp
import numpy as np

from ...config import boxcar_widths, drift_plan, lorentzian_widths, none_if_auto
from ...core.data_array import DataArray
from ...kernels.kernel_manager import KernelManager, ceil_div
from ...utils.gpu import require_jetsum
from ...utils.log import get_logger
from .plans import _drift_trials

logger = get_logger('hyperseti.dedoppler')

if TYPE_CHECKING:
    from types import ModuleType

    from jetsum import EsamPlan, LorentzianPlan, NarrowbandConfig, SearchResult

TRACK_BLOCK = 256
TRACKS_PER_LAUNCH = 1 << 20     # limits the memory of JetsumMan.refine and extents

# The kernel runs one thread per track. A track is a mask (drift trial with its smearing) at an
# output channel c, combined with a running sum of `width` channels over c .. c + width - 1.
# In time sample t the mask covers S = len[t] channels from c + start[t], so the combined
# filter there is a trapezoid of L = S + width - 1 channels, as in smearCorrKernel.
track_snr_kernel = cp.RawKernel(r'''
/* S/N of a track over the samples that are in band and not blanked. The sum is divided by the
   noise of those samples alone, so that S/N stays calibrated on a partly blanked track. Tracks
   that keep less than half of the variance of the filter give 0, like the min_valid rule of the
   dedoppler kernel. Samples that are not finite are left out too.
   If var_out is given, snr takes the sum itself and var_out its noise variance, without that rule.
   data, blank: (T x B x F); start, len: (mask x T); mask, beam, chan, width, snr: (N) */
extern "C" __global__
void trackSnrKernel(const float* __restrict__ data, const unsigned char* __restrict__ blank,
                    const int* __restrict__ start, const int* __restrict__ len,
                    const int* __restrict__ mask, const int* __restrict__ beam,
                    const int* __restrict__ chan, const int* __restrict__ width,
                    float* __restrict__ snr, float* __restrict__ var_out,
                    const int T, const int B, const int F, const int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int b = beam[i], c = chan[i], W = width[i];
    const int* __restrict__ m_start = start + (long long)mask[i] * T;
    const int* __restrict__ m_len = len + (long long)mask[i] * T;

    float acc = 0.0f, var = 0.0f, var_full = 0.0f;
    for (int t = 0; t < T; t++) {
        const int S = m_len[t];
        const int L = S + W - 1;
        const int top = min(S, W);
        const long long row = ((long long)t * B + b) * F;
        for (int k = 0; k < L; k++) {
            const float w = (float)min(min(k + 1, L - k), top);
            var_full += w * w;
            const int f = c + m_start[t] + k;
            if (f < 0 || f >= F || (blank && blank[row + f]) || !isfinite(data[row + f])) continue;
            acc += w * data[row + f];
            var += w * w;
        }
    }
    if (var_out) { snr[i] = acc; var_out[i] = var; return; }
    snr[i] = (var > 0.0f && 2.0f * var >= var_full) ? acc * rsqrtf(var) : 0.0f;
}
''', 'trackSnrKernel')


class BestTrials(NamedTuple):
    """Best drift trial and boxcar width at each channel, every array of shape (N_beam, N_chan).

    A running sum of ``width`` channels at channel c covers c to c + width - 1, so the signal
    is centred on channel c + width // 2.
    """
    snr: cp.ndarray          #: float32, S/N of the best combination
    trial: cp.ndarray        #: int32, index of its drift trial
    width: cp.ndarray        #: int32, its boxcar width in channels
    rank: cp.ndarray         #: float32, score for peak finding; -1e30 at or below the threshold
    lorentzian: bool = False #: True when S/N came from the Lorentzian template bank


def search_config(data_array: DataArray, config: dict) -> NarrowbandConfig:
    """jetsum settings for a hyperseti config.

    Args:
        data_array (DataArray): Data to search, shape (time, beam_id, frequency).
        config (dict): Canonical pipeline config; reads ``dedoppler`` and ``hitsearch.boxcar_search``.

    Returns:
        NarrowbandConfig: Settings of the search.

    Raises:
        ImportError: If jetsum is not installed.
        ValueError: If the data have a single time sample.
    """
    jetsum = require_jetsum()
    dd_conf = config['dedoppler']
    if data_array.shape[0] < 2:
        raise ValueError("dedoppler.kernel 'jetsum' needs at least 2 time samples: use 'ddsk' or 'dedoppler'")
    smearing = dd_conf['jetsum']['smearing'] if dd_conf['apply_smearing_corr'] else False
    # The trials of the hybrid plan are spaced so that their tracks can be built from shared pieces
    shared = {'tracks': 'shared'} if _wants_shared_tracks(config) and _can_share_tracks(jetsum) else {}
    # Hits refer to drift trials by index, so jetsum is given hyperseti's own trials
    shifts = _drift_trials(data_array, dd_conf['max_dd'], none_if_auto(dd_conf['min_dd']), drift_plan(config))
    return jetsum.NarrowbandConfig(
        n_time=data_array.shape[0],
        tsamp=float(data_array.time.step.to('s').value),
        foff=float(data_array.frequency.step.to('Hz').value),
        shifts=shifts,
        smearing=smearing,
        n_boxcar=len(boxcar_widths(config)),
        rank='mean' if smearing else 'snr',
        **shared,
    )


def _wants_shared_tracks(config: dict) -> bool:
    """True if the drift trials of a config can share sums: the hybrid plan with exact smearing."""
    dd_conf = config['dedoppler']
    return (drift_plan(config) == 'hybrid' and bool(dd_conf['apply_smearing_corr'])
            and dd_conf['jetsum']['smearing'] == 'exact')


def _can_share_tracks(jetsum: ModuleType) -> bool:
    """True if the installed jetsum has shared tracks, which version 0.5.0 lacks."""
    return 'tracks' in {f.name for f in fields(jetsum.NarrowbandConfig)}


class JetsumMan(KernelManager):
    """Kernel manager for the jetsum search: holds its plan and workspace between gulps."""

    def __init__(self) -> None:
        """Create the manager; the search is planned by the first ``init()`` call.

        Raises:
            ImportError: If jetsum is not installed.
        """
        super().__init__('JetsumMan')
        self._jetsum = require_jetsum()
        self._key = None
        self._plan: EsamPlan | LorentzianPlan | None = None
        self._is_lorentzian = False
        self._gains = {}
        self._lorentzian: dict[int, tuple[cp.ndarray, cp.ndarray]] = {}
        self.search = None

    def init(self, data_array: DataArray, config: dict) -> None:
        """Plan the search for one shape of gulp. A call with the same shape and settings does nothing.

        Args:
            data_array (DataArray): Gulp, shape (N_time, N_beam, N_chan).
            config (dict): Canonical pipeline config (see ``search_config``).
        """
        settings = search_config(data_array, config)
        planner = config['dedoppler']['jetsum']['planner']
        l_widths = lorentzian_widths(config)
        width_tol = float(config['dedoppler']['jetsum']['lorentzian']['width_tol']) if l_widths is not None else 0.0
        key = (settings, planner, tuple(l_widths) if l_widths is not None else None, width_tol, data_array.shape)
        if self._plan is not None and key == self._key:
            return
        self.free()

        if l_widths is not None:
            require_jetsum(lorentzian=True)
        if _wants_shared_tracks(config) and not _can_share_tracks(self._jetsum):
            logger.warning(f"dedoppler.plan 'hybrid' is slower than it could be: jetsum {self._jetsum.__version__} "
                           "cannot share sums between drift trials. Update it with 'pip install --upgrade jetsum', "
                           "or set dedoppler.plan to 'stepped' (--plan stepped).")
        search = self._jetsum.NarrowbandSearch(settings)
        _, n_beam, n_chan = data_array.shape
        if l_widths is not None:
            self._plan = search.lorentzian_plan(
                n_chan, n_beam, widths=tuple(l_widths), width_tol=width_tol, flags=planner, output='both',
            )
            self._is_lorentzian = True
            widths_arr = cp.asarray(l_widths, dtype=cp.int32)
            # Template of each width, and 1 / noise of each trial filtered with it
            self._lorentzian = {
                int(w): (cp.asarray(k, dtype=cp.float32), cp.asarray(1 / self._plan.norms[:, i], dtype=cp.float32))
                for i, (w, k) in enumerate(zip(l_widths, self._plan.kernels))
            }
        else:
            # 'both' gives the best trial one channel wide, and the best of all widths, in one pass
            self._plan = search.plan(n_chan, n_beam, flags=planner, output='both' if len(search.widths) > 1 else 'max')
            self._is_lorentzian = False
            widths_arr = cp.asarray(search.widths, dtype=cp.int32)
        self.search, self._key = search, key
        start, width = search.bank.to_tracks()
        self.workspace.update(
            start=cp.ascontiguousarray(cp.asarray(start, dtype=cp.int32)),
            len=cp.ascontiguousarray(cp.asarray(width, dtype=cp.int32)),
            # 1 / sqrt(mean smearing width) of each trial
            weight=cp.asarray(np.sqrt(np.count_nonzero(width, axis=1) / width.sum(axis=1)), dtype=cp.float32),
            widths=widths_arr,
        )
        logger.debug(f"JetsumMan: {self._plan.describe()}")

    @property
    def nbytes(self) -> int:
        """Total workspace memory in bytes, including the jetsum plan."""
        return super().nbytes + (0 if self._plan is None else self._plan.workspace_bytes)

    def free(self) -> None:
        """Drop the plan and the workspace buffers."""
        if self._plan is not None:
            self._plan.destroy()
        self._plan, self.search, self._key = None, None, None
        self._is_lorentzian = False
        self._gains = {}
        self._lorentzian = {}
        super().free()

    def _track_snr(self, data: cp.ndarray, blank_mask: cp.ndarray | None, *tracks: cp.ndarray,
                   sums: bool = False) -> cp.ndarray | tuple[cp.ndarray, cp.ndarray]:
        """S/N of tracks given as arrays (trial, beam, channel, width) of equal length, from valid samples only.

        With ``sums``, returns the weighted sum of each track and its noise variance instead.
        """
        n = len(tracks[0])
        # None is passed as a null pointer: nothing is blanked
        blank = None if blank_mask is None else cp.ascontiguousarray(blank_mask).view(cp.uint8)
        tracks = [cp.ascontiguousarray(cp.asarray(a, dtype=cp.int32)) for a in tracks]
        snr = cp.empty(n, dtype=cp.float32)
        var = cp.empty(n, dtype=cp.float32) if sums else None
        track_snr_kernel(
            (ceil_div(n, TRACK_BLOCK),), (TRACK_BLOCK,),
            (data, blank, self.workspace['start'], self.workspace['len'], *tracks, snr, var,
             *(np.int32(v) for v in data.shape), np.int32(n)),
        )
        return (snr, var) if sums else snr

    def _data(self, data_array: DataArray) -> cp.ndarray:
        """Contiguous float32 data of a gulp, checked against ``init()``."""
        if self._plan is None:
            raise RuntimeError("JetsumMan.init() must be called first")
        if data_array.shape != self._key[-1]:
            raise RuntimeError(f"JetsumMan: data shape {data_array.shape} does not match init() {self._key[-1]}")
        return cp.ascontiguousarray(cp.asarray(data_array.data), dtype=cp.float32)

    def execute(self, data_array: DataArray, threshold: float,
                blank_mask: cp.ndarray | None = None) -> list[BestTrials]:
        """Search a gulp for the best drift trial and boxcar width at each channel.

        A boxcar search gives two results from one pass over the data: the best trial one channel
        wide, and the best combination of trial and width.

        jetsum counts samples that are blanked or out of band as zeros, which lowers the S/N of
        their tracks. The S/N of such tracks is computed again from their valid samples. This is
        needed only above threshold / sqrt(2), because a track is kept only if at least half of
        its noise variance is valid. The choice of trial is left as jetsum made it.

        The Lorentzian bank corrects the S/N in jetsum, for every trial and template, also at the
        edges of the band. Its second result is the best combination of trial and template.

        Args:
            data_array (DataArray): Normalized gulp, with blanked samples set to zero.
            threshold (float): S/N threshold.
            blank_mask (cp.ndarray): Boolean mask (N_time, N_beam, N_chan) of blanked samples.

        Returns:
            list of BestTrials: One result, or in a boxcar search two, for each beam and channel.
        """
        x, plan = self._data(data_array), self._plan
        plan.rank_threshold = float(threshold)
        valid = None if blank_mask is None else ~cp.ascontiguousarray(blank_mask, dtype=cp.bool_)
        if self._is_lorentzian:
            # A mask is needed even if nothing is blanked, for the noise at the edges of the band
            out = plan(x, valid=cp.ones(x.shape, dtype=cp.bool_) if valid is None else valid)
            narrow = self._best_trials(out.narrow, 1, plan.rank is not None, x, float(threshold), blank_mask)
            wide_w = self.workspace['widths'][out.wide.width]
            wide = BestTrials(
                out.wide.snr, out.wide.mask, wide_w,
                cp.where(out.wide.snr > threshold, out.wide.snr, cp.float32(-1e30)),
                lorentzian=True,
            )
            return [narrow, wide]
        finite = cp.isfinite(x)
        eff_blank = blank_mask
        if not bool(finite.all()):
            x = cp.where(finite, x, cp.float32(0))
            valid = finite if valid is None else (valid & finite)
            eff_blank = ~valid
        out = plan(x, valid=valid)
        if plan.output == 'max':        # one width
            return [self._best_trials(out, 1, plan.rank is not None, x, float(threshold), eff_blank)]
        return [self._best_trials(out.narrow, 1, plan.rank is not None, x, float(threshold), eff_blank),
                self._best_trials(out.wide, plan.widths[-1], False, x, float(threshold), eff_blank)]

    def _best_trials(self, best: SearchResult, widest: int, ranked: bool, x: cp.ndarray, threshold: float,
                     blank_mask: cp.ndarray | None) -> BestTrials:
        """S/N from valid samples, and peak-finding score, of a jetsum result with boxcars of up to ``widest``."""
        snr = best.snr
        width = cp.ones_like(best.width) if widest == 1 else self.workspace['widths'][best.width]

        redo = snr > threshold / np.sqrt(2.0)
        if blank_mask is None:
            # Only tracks that leave the band can have missing samples
            lo, hi = self.search.bank.extent
            hi += widest - 1
            redo[:, max(-lo, 0):max(x.shape[2] - max(hi, 0), 0)] = False
        beam, chan = cp.nonzero(redo)
        if len(chan):
            snr[beam, chan] = self._track_snr(x, blank_mask, best.mask[beam, chan], beam, chan, width[beam, chan])

        score = snr * self.workspace['weight'][best.mask] if ranked else snr
        return BestTrials(snr, best.mask, width, cp.where(snr > threshold, score, cp.float32(-1e30)))

    def refine(self, data_array: DataArray, best: BestTrials, threshold: float, blank_mask: cp.ndarray | None,
               beam: int, snr: np.ndarray, channel: np.ndarray, trial: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Boxcar width and central channel of the peaks of one beam, and the drift trial of wide ones.

        Hits of the widest of several boxcars are given the drift trial with the highest S/N per
        root smearing channel among those above the threshold (see the module docstring).

        Args:
            data_array (DataArray): The gulp given to ``execute()``.
            best (BestTrials): The result in which the peaks were found.
            threshold (float): S/N threshold.
            blank_mask (cp.ndarray): As in ``execute()``.
            beam (int): Beam in which the peaks were found.
            snr (np.ndarray): S/N of each peak.
            channel (np.ndarray): Channel of each peak in ``best``.
            trial (np.ndarray): Drift trial of each peak.

        Returns:
            tuple: NumPy arrays ``(snr, channel, trial, boxcar_size)``; ``channel`` is now the
            channel at the centre of the boxcar.
        """
        width = cp.asnumpy(best.width[beam][cp.asarray(channel)]).astype('int64')
        if self._is_lorentzian:
            # Lorentzian templates are symmetric, so channel is already the signal centre
            return snr, channel.astype('int32'), trial, width
        n_chan, n_trial = data_array.shape[2], self.search.bank.n_mask
        centre = np.minimum(channel + width // 2, n_chan - 1).astype('int32')
        widest = self.search.widths[-1]
        if widest == 1 or not self.search.config.smearing:
            return snr, centre, trial, width

        snr, trial = snr.copy(), trial.copy()
        data = self._data(data_array)
        wide = np.flatnonzero(width == widest)
        n_batch = max(1, TRACKS_PER_LAUNCH // n_trial)
        for i in range(0, len(wide), n_batch):
            sel = wide[i:i + n_batch]
            n = len(sel) * n_trial
            out = self._track_snr(data, blank_mask, cp.tile(cp.arange(n_trial), len(sel)), cp.full(n, beam),
                                  cp.repeat(cp.asarray(channel[sel]), n_trial), cp.full(n, widest))
            out = out.reshape(len(sel), n_trial)
            above = out > float(threshold)
            score = cp.where(above, out * self.workspace['weight'], cp.float32(-1e30))
            choice = score.argmax(axis=1)
            has_above = cp.asnumpy(above.any(axis=1))
            if has_above.any():
                sel_ok = sel[has_above]
                ok_gpu = cp.asarray(has_above)
                choice_ok = choice[ok_gpu]
                trial[sel_ok] = cp.asnumpy(choice_ok)
                snr[sel_ok] = cp.asnumpy(cp.take_along_axis(out[ok_gpu], choice_ok[:, None], axis=1)[:, 0])
        return snr, centre, trial, width

    def extents(self, data_array: DataArray, trial: np.ndarray, beam: np.ndarray, channel: np.ndarray,
                width: np.ndarray, threshold: float, max_extent: int = 512,
                blank_mask: cp.ndarray | None = None,
                lorentzian: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Extent of each hit in channels, measured with the hit's own drift rate and filter.

        Args:
            data_array (DataArray): The gulp given to ``execute()``.
            trial (array): Drift trial of each hit.
            beam (array): Beam of each hit.
            channel (array): Channel of each hit (centre of its boxcar).
            width (array): Boxcar width of each hit.
            threshold (float): S/N level that defines the signal edge.
            max_extent (int): Maximum number of channels to scan on each side.
            blank_mask (cp.ndarray): As in ``execute()``.
            lorentzian (bool | None): Whether the hits came from the Lorentzian template bank.
                Defaults to ``self._is_lorentzian``; pass ``False`` for the unfiltered narrow
                pass of a Lorentzian search so ``width == 1`` is not convolved with the FWHM=1
                Lorentzian kernel.

        Returns:
            (np.ndarray, np.ndarray): int32 ``(edge_l, edge_u)`` per hit, as ``SignalExtentMan.execute``.
        """
        use_lorentzian = self._is_lorentzian if lorentzian is None else bool(lorentzian)
        data, n_chan, n_hit = self._data(data_array), data_array.shape[2], len(trial)
        edges = np.zeros((2, n_hit), dtype='int32')
        order = np.argsort(width, kind='stable')
        trial, beam, channel = (cp.asarray(a, dtype=cp.int32) for a in (trial, beam, channel))
        for w in np.unique(width):
            of_w = order[np.searchsorted(width[order], w):np.searchsorted(width[order], w, side='right')]
            if use_lorentzian and int(w) in self._lorentzian:
                # The filtered row around each hit, and the valid part of its noise variance: a
                # convolution with the squared template, as in jetsum
                k_gpu, inv_norm = self._lorentzian[int(w)]
                h = int(k_gpu.size) // 2
                offset = cp.arange(-max_extent - h, max_extent + h + 1, dtype=cp.int32)
                n_fft = 1 << (len(offset) + int(k_gpu.size) - 2).bit_length()
                fk = cp.fft.rfft(cp.stack((k_gpu, k_gpu**2 / (k_gpu**2).sum())), n=n_fft, axis=1)
                n_cells = cp.asarray(self.search.bank.n_cells, dtype=cp.float32)
                n_batch = max(1, TRACKS_PER_LAUNCH // len(offset))
                for i in range(0, len(of_w), n_batch):
                    sel = of_w[i:i + n_batch]
                    sel_gpu, n = cp.asarray(sel), len(sel) * len(offset)
                    g = channel[sel_gpu]
                    chan = g[:, None] + offset
                    sums = cp.stack(self._track_snr(
                        data, blank_mask, cp.repeat(trial[sel_gpu], len(offset)),
                        cp.repeat(beam[sel_gpu], len(offset)), chan.ravel(), cp.ones(n), sums=True,
                    )).reshape(2, len(sel), -1)
                    sums *= (chan >= 0) & (chan < n_chan)       # the plan has no output outside the band
                    F = cp.fft.rfft(sums, n=n_fft, axis=2)
                    conv = cp.fft.irfft(F * fk[:, None, :], n=n_fft, axis=2)[:, :, 2 * h:2 * h + 2 * max_extent + 1]
                    fraction = cp.minimum(conv[1] / n_cells[trial[sel_gpu], None], 1.0)
                    enough = fraction >= 0.5 - 1e-5             # as min_valid in execute()
                    row = cp.where(enough, conv[0] * inv_norm[trial[sel_gpu], None]
                                   / cp.sqrt(cp.where(enough, fraction, 1.0)), 0.0)
                    above = row > float(threshold)
                    stop = cp.minimum(max_extent, n_chan - g)
                    first = cp.maximum(-max_extent, -g)
                    up, down = ~above[:, max_extent:], ~above[:, max_extent::-1]
                    eu = cp.where(up.any(axis=1), cp.minimum(up.argmax(axis=1), stop), stop)
                    el = cp.where(down.any(axis=1), cp.maximum(-down.argmax(axis=1), first), first)
                    edges[:, sel] = cp.asnumpy(cp.stack((el, eu)))
                continue
            w_int = int(w)
            lo_ext, hi_ext = self.search.bank.extent
            g_w = channel[cp.asarray(of_w)]
            near_edge = bool((g_w - max_extent - w_int // 2 + lo_ext < 0).any()
                             or (g_w + max_extent - w_int // 2 + w_int - 1 + hi_ext > n_chan).any())
            if w_int > 1 and (blank_mask is not None or near_edge):
                # With blanking or band-edge truncation, single-channel S/N values have varying
                # valid variances and cannot be summed with a constant full-band gain; evaluate
                # the exact trapezoid S/N directly.
                offset = cp.arange(-max_extent - w_int // 2, max_extent + 1 - w_int // 2, dtype=cp.int32)
                n_batch = max(1, TRACKS_PER_LAUNCH // len(offset))
                for i in range(0, len(of_w), n_batch):
                    sel = of_w[i:i + n_batch]
                    sel_gpu, n = cp.asarray(sel), len(sel) * len(offset)
                    g = channel[sel_gpu]
                    row = self._track_snr(
                        data, blank_mask, cp.repeat(trial[sel_gpu], len(offset)),
                        cp.repeat(beam[sel_gpu], len(offset)), (g[:, None] + offset).ravel(),
                        cp.full(n, w_int, dtype=cp.int32),
                    ).reshape(len(sel), -1)
                    above = row > float(threshold)
                    stop = cp.minimum(max_extent, n_chan - g)
                    first = cp.maximum(-max_extent, -g)
                    up, down = ~above[:, max_extent:], ~above[:, max_extent::-1]
                    eu = cp.where(up.any(axis=1), cp.minimum(up.argmax(axis=1), stop), stop)
                    el = cp.where(down.any(axis=1), cp.maximum(-down.argmax(axis=1), first), first)
                    edges[:, sel] = cp.asnumpy(cp.stack((el, eu)))
                continue
            # A run of w + 2 max_extent tracks per hit, without the boxcar, gives the filtered
            # row around the hit as a running sum
            offset = cp.arange(-max_extent - w_int // 2, max_extent - w_int // 2 + w_int, dtype=cp.int32)
            gain = cp.asarray(self._boxcar_gain(w_int))
            n_batch = max(1, TRACKS_PER_LAUNCH // len(offset))
            for i in range(0, len(of_w), n_batch):
                sel = of_w[i:i + n_batch]
                sel_gpu, n = cp.asarray(sel), len(sel) * len(offset)
                g = channel[sel_gpu]
                snr = self._track_snr(data, blank_mask, cp.repeat(trial[sel_gpu], len(offset)),
                                      cp.repeat(beam[sel_gpu], len(offset)), (g[:, None] + offset).ravel(), cp.ones(n))
                total = cp.zeros((len(sel), len(offset) + 1), dtype=cp.float64)
                cp.cumsum(snr.reshape(len(sel), -1), axis=1, dtype=cp.float64, out=total[:, 1:])
                row = (total[:, w_int:] - total[:, :-w_int]) * gain[trial[sel_gpu], None]     # offsets -max_extent .. max_extent
                above = row > float(threshold)
                # First channel not above the threshold on each side, or the end of the scan
                stop = cp.minimum(max_extent, n_chan - g)
                first = cp.maximum(-max_extent, -g)
                up, down = ~above[:, max_extent:], ~above[:, max_extent::-1]
                eu = cp.where(up.any(axis=1), cp.minimum(up.argmax(axis=1), stop), stop)
                el = cp.where(down.any(axis=1), cp.maximum(-down.argmax(axis=1), first), first)
                edges[:, sel] = cp.asnumpy(cp.stack((el, eu)))
        return edges[0], edges[1]

    def _boxcar_gain(self, width: int) -> np.ndarray:
        """S/N of a running sum of ``width`` channels, over the sum of the S/N at each channel, per trial."""
        if width not in self._gains:
            bank = self.search.bank
            self._gains[width] = bank.norm / bank.widened(width).norm
        return self._gains[width]

    def __del__(self) -> None:
        """Release the plan and workspace so CuPy's pool can reuse the memory."""
        try:
            self.free()
        except Exception:       # interpreter shutdown
            pass
