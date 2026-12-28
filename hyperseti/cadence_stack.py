"""Joint search of the ON scans of a cadence (experimental, opt-in).

``find_et_cadence`` searches every scan on its own and then matches hits, so a signal must exceed the
threshold in every ON scan. ``stack_cadence`` adds the ON scans along common tracks before the
threshold is applied, which finds signals down to about 1/sqrt(N_ON) of that strength, and measures
all scans, also the OFF scans, on the same track. In outline, for each gulp:

1. Every scan goes through ``GulpPipeline`` as usual: per-scan hits, and data in which they are blanked.
2. ``StackMan`` searches the blanked ON scans together (kernels/stack_search.py).
3. The tracks found, and the per-scan hits of the ON scans, are refined on the data before blanking,
   and each scan is measured on the refined track.
4. Each track is checked (``StackConfig``). The first check that fails gives its ``reason``.
5. The same with the labels ON and OFF swapped. What passes there cannot come from the target.

This is not an ``EventSearch``: those work on hit tables alone and must not read data files.

ON-scan stacking, measuring the OFF scans on the track, most of the checks and the swapped control
follow octodrift (MIT licence, Copyright (c) 2026 torlakciksahin). The code here is not octodrift's.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from .cadence import Scan, check_cadence, parse_cadence
from .config import on_off_configs
from .gpu import cp, require_cupy
from .log import get_logger
from .significance import sum_sigma

logger = get_logger('hyperseti.cadence')

EARTH_ACCEL = 1.5 * 8.24e-15        # Hz/s^2 per Hz: 1.5 times the largest that Earth's rotation causes
_GATHER = 6_000_000                # samples read at a time while refining tracks


@dataclass
class StackConfig:
    """Thresholds of the joint search. S/N and sigma are in units of the noise; sigma is for one trial."""
    threshold: float = 7.0          # sigma of the summed ON scans
    min_scan: float = 1.5           # S/N that every ON scan must reach in the joint search
    rest: float = 4.0               # S/N of the ON scans without the strongest one
    off: float = 4.0                # reject if one OFF scan reaches this S/N on the track ...
    off_ratio: float = 0.1          # ... and this fraction of the mean ON scan
    off_joint: float = 3.0          # the same for the sum of the OFF scans
    off_joint_ratio: float = 0.2
    min_travel: float = 2.0         # channels the track must move during the cadence
    min_steady: float = 0.2         # weakest over strongest ON scan
    max_scatter: float = 1.5        # reject tracks without a per-scan hit where parallel tracks scatter this much
    off_near: int = 1024            # reject if an OFF hit of similar drift lies this close (channels; 0: off)
    flatten: int = 128              # channels per block for removing broadband pulses (kernels/burst_search.py; 0: off)
    family: int = 5                 # reject if this many tracks with OFF power nearby share the drift (0: off)
    max_accel: float | None = None  # Hz/s^2; None: 1.5 times the largest of Earth's rotation
    control: bool = True            # also search with ON and OFF swapped


@dataclass
class StackResult:
    """Tracks found by ``stack_cadence``.

    Attributes:
        tracks (pd.DataFrame): One row per track, strongest first. ``reason`` is '' for candidates.
        control (pd.DataFrame): The same with ON and OFF swapped, or None.
        scans (list of Scan): Per-scan hit tables, as in ``CadenceResult``.
    """
    tracks: pd.DataFrame
    control: pd.DataFrame | None
    scans: list = field(default_factory=list)

    @property
    def candidates(self) -> pd.DataFrame:
        """Tracks that pass every check."""
        return self.tracks[self.tracks['reason'] == '']

    def to_events(self) -> pd.DataFrame:
        """Candidates in the format of ``cadence.find_events``: one row per (event, ON scan)."""
        rows = []
        for event, (_, t) in enumerate(self.candidates.iterrows()):
            for i, s in enumerate(self.scans):
                if s.is_on:
                    dt = (s.tstart - self.scans[0].tstart) * 86400.0
                    rows.append(dict(
                        event_id=event, scan_idx=i, filename=s.filename,
                        f_start=t['f_start'] + (t['drift_rate'] * dt + t['accel'] * dt ** 2 / 2) / 1e6,
                        drift_rate=t['drift_rate'] + t['accel'] * dt, snr=t[f'snr_{i}'], sigma=t['sigma']))
        return pd.DataFrame(rows, columns=['event_id', 'scan_idx', 'filename', 'f_start', 'drift_rate', 'snr', 'sigma'])


class _Tracks:
    """S/N along curved tracks through all scans of one gulp.

    A track is (x, d, a, p, w): channel x and slope d at time p, acceleration a, filter width w.
    Times count samples from the start of the first scan; channels per sample throughout.
    """

    def __init__(self, scans: list, epoch: np.ndarray):
        """Prepare running sums. ``scans``: normalized data (N_time, N_chan) of each scan."""
        self.n_time, self.n_chan = scans[0].shape
        self.epoch = epoch
        # In double precision: a bright signal would otherwise leave rounding errors in all later channels
        self.cum = [cp.pad(cp.cumsum(x, axis=1, dtype=cp.float64), ((0, 0), (1, 0))) for x in scans]

    def rows(self, tracks: np.ndarray, scans: Sequence[int]):
        """S/N in every time sample: cupy array (*tracks.shape[:-1], len(scans), N_time)."""
        x, d, a, p, w = (cp.asarray(tracks[..., i])[..., None] for i in range(5))
        t = cp.arange(self.n_time)
        width = cp.maximum(cp.rint(w), 1).astype(cp.int64)
        out = cp.empty((*tracks.shape[:-1], len(scans), self.n_time), dtype=cp.float32)
        for k, s in enumerate(scans):
            u = self.epoch[s] + t - p
            lo = cp.rint(x + d * u + a * u * u / 2 - (width - 1) / 2).astype(cp.int64)
            ok = (lo >= 0) & (lo + width <= self.n_chan)
            lo = cp.clip(lo, 0, self.n_chan - width)
            out[..., k, :] = (self.cum[s][t, lo + width] - self.cum[s][t, lo]) * ok / cp.sqrt(width)
        return out

    def refine(self, tracks: np.ndarray, on: Sequence[int], lever: np.ndarray, max_accel: float) -> np.ndarray:
        """Move tracks to the nearby position, drift and acceleration with the largest sum over the ON scans."""
        out = tracks.copy()
        longest = lever.max(initial=1)
        # A drift measured in one scan is good to half a channel over that scan
        n_d = int(np.ceil(longest / (self.n_time - 1)))
        n_a = int(np.ceil(0.5 * max_accel * longest ** 2 / 0.8)) if max_accel > 0 else 0
        g = np.stack(np.meshgrid(0.5 * np.arange(-2, 3), 0.5 * np.arange(-n_d, n_d + 1),
                                 np.linspace(-1, 1, 2 * n_a + 1) if n_a else np.zeros(1), indexing='ij'), -1).reshape(-1, 3)
        batch = max(_GATHER // (len(g) * len(on) * self.n_time), 1)
        for i in range(0, len(tracks), batch):
            q, size = tracks[i:i + batch], np.maximum(tracks[i:i + batch, 4], 1)
            c = np.repeat(q[:, None], len(g), 1)
            c[..., 0] += g[:, 0] * size[:, None]
            c[..., 1] += g[:, 1] * (size / lever[i:i + batch])[:, None]
            if n_a:
                c[..., 2] = g[:, 2] * max_accel
            best = cp.asnumpy(self.rows(c, on).sum(axis=(-1, -2)).argmax(axis=1))
            out[i:i + batch] = c[np.arange(len(q)), best]
        return out

    def measure(self, tracks: np.ndarray, on: Sequence[int], off: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """S/N of every scan, shape (N_track, N_scan), and of the sum of the OFF scans.

        An OFF scan gets the best of five positions across the track. Its samples are limited to the
        level of the ON scans, so that a bright signal crossing the track is not taken for one on it.
        The sum takes the same position in all OFF scans: adding the best of each would reach 2 to 3
        in noise alone, and reject real signals.
        """
        out, joint = np.zeros((len(tracks), len(self.cum))), np.zeros(len(tracks))
        root = self.n_time ** 0.5
        for i in range(0, len(tracks), 4096):
            q = tracks[i:i + 4096]
            z = self.rows(q, on).sum(axis=-1) / root
            out[i:i + 4096, on] = cp.asnumpy(z)
            if len(off):
                c = np.repeat(q[:, None], 5, 1)
                c[..., 0] += np.arange(-2, 3) * np.maximum(q[:, 4:5], 1) / 2
                cap = cp.maximum(z.mean(axis=1) / root, 1)[:, None, None, None]
                r = cp.minimum(self.rows(c, off), cap).sum(axis=-1) / root
                out[i:i + 4096, off] = cp.asnumpy(r.max(axis=1))
                joint[i:i + 4096] = cp.asnumpy(r.sum(axis=2).max(axis=1)) / len(off) ** 0.5
        return out, joint

    def scatter(self, tracks: np.ndarray, on: Sequence[int], n: int = 256) -> np.ndarray:
        """Spread of the joint S/N of ``n`` tracks parallel to each track, 1 in plain noise.

        Only the spread below the median counts. Other lines of the same signal, such as the sidebands of
        a carrier, raise some of the tracks, and must not be taken for noise.
        """
        out = np.ones(len(tracks))
        j = np.arange(n)
        side = np.where(j % 2, 1, -1) * (j // 2 + 3)
        for i in range(0, len(tracks), 1024):
            q = tracks[i:i + 1024]
            c = np.repeat(q[:, None], n, 1)
            c[..., 0] += side * (np.maximum(q[:, 4:5], 1) + np.abs(q[:, 1:2]) / 2)
            z = cp.clip(self.rows(c, on), -3, 3).sum(axis=(-1, -2)) / (len(on) * self.n_time) ** 0.5
            mid, one, two = cp.percentile(z, cp.asarray([50, 15.87, 4.55]), axis=1)
            out[i:i + 1024] = cp.asnumpy(cp.maximum(mid - one, (mid - two) / 1.69))
        return out


def _strongest(x: np.ndarray, slope: np.ndarray, half: np.ndarray, strength: np.ndarray, n_time: int) -> np.ndarray:
    """Indices, strongest first, of the tracks that no stronger track comes close to within one scan."""
    mid = x + slope * (n_time - 1) / 2
    order = np.argsort(mid, kind='stable')
    reach = 2 * half.max(initial=0) + 2 * np.abs(slope).max(initial=0) * n_time
    lo, hi = np.searchsorted(mid[order], mid - reach), np.searchsorted(mid[order], mid + reach)
    keep = []
    dropped = np.zeros(len(x), dtype=bool)
    for i in np.argsort(-strength, kind='stable'):
        if dropped[i]:
            continue
        keep.append(i)
        j = order[lo[i]:hi[i]]
        d0 = x[j] - x[i]
        d1 = d0 + (slope[j] - slope[i]) * (n_time - 1)
        gap = np.where(d0 * d1 <= 0, 0.0, np.minimum(np.abs(d0), np.abs(d1)))
        dropped[j[gap <= half[j] + half[i]]] = True
    return np.array(keep, dtype=int)


class _GulpStack:
    """Joint search of one gulp for one choice of ON scans."""

    def __init__(self, on: np.ndarray, epoch: np.ndarray, max_slope: float, max_accel: float, conf: StackConfig,
                 n_acc: int):
        """``on``: which scans to add. The rest as in ``_Tracks`` and ``StackConfig``."""
        from .kernels.stack_search import StackMan
        self.on, self.off = np.flatnonzero(on), np.flatnonzero(~on)
        self.epoch, self.conf, self.n_acc = epoch, conf, n_acc
        self.max_slope, self.max_accel = max_slope, max_accel
        self.ref = self.on[len(self.on) // 2]
        self.stack = StackMan()

    def search(self, clean: _Tracks, blanked: list, hits: list[pd.DataFrame], shift_of) -> pd.DataFrame:
        """Find, refine, measure and check tracks. Times in the result refer to the reference scan."""
        conf, n_time, on, off = self.conf, clean.n_time, self.on, self.off
        half = (n_time - 1) / 2
        self.stack.init(clean.n_chan, n_time, self.epoch[on] - self.epoch[self.ref], self.max_slope, self.max_accel,
                        self.n_acc)
        sigma, track = self.stack.execute([blanked[s] for s in on], conf.min_scan)
        from cupyx.scipy.ndimage import maximum_filter1d
        # Refinement can add a little, so start a bit below the threshold
        peak = cp.flatnonzero((sigma >= conf.threshold - 0.3) & (sigma == maximum_filter1d(sigma, 33)))
        chan = cp.asnumpy(peak)
        x, d, a = self.stack.tracks(chan, cp.asnumpy(track[peak]))
        middle = self.epoch + half
        weak = np.stack([x + d * half, d, a, np.full(len(x), middle[self.ref]), np.maximum(np.rint(np.abs(d)), 1)], 1)
        parts, weakly = [weak], [np.ones(len(weak), bool)]
        for s in on:
            h = hits[s]
            if len(h):
                d = shift_of(h['drift_rate'].to_numpy()) / (n_time - 1)
                x = h['gulp_channel_idx'].to_numpy(dtype=float)
                parts.append(np.stack([x + d * half, d, np.zeros(len(h)), np.full(len(h), middle[s]),
                                       np.maximum(np.rint(np.abs(d)), 1)], 1))
                weakly.append(np.zeros(len(h), bool))
        t, weakly = np.concatenate(parts), np.concatenate(weakly)
        if not len(t):
            return pd.DataFrame()
        for p in np.unique(t[:, 3]):        # the lever arm depends on the scan a track comes from
            sel = t[:, 3] == p
            t[sel] = clean.refine(t[sel], on, np.full(sel.sum(), np.abs(middle[on] - p).max() + n_time / 2),
                                  self.max_accel)
        # Quote every track at the middle of the reference scan
        u = middle[self.ref] - t[:, 3]
        t[:, 0] += t[:, 1] * u + t[:, 2] * u * u / 2
        t[:, 1] += t[:, 2] * u
        t[:, 3] = middle[self.ref]
        z, off_joint = clean.measure(t, on, off)
        zon, zoff = z[:, on], z[:, off]
        joint = zon.sum(axis=1) / np.sqrt(len(on))
        sig = sum_sigma(np.maximum(joint, 0), self.n_acc, len(on) * n_time * t[:, 4])
        # Sidelobes of a bright signal reach further than its filter: about sqrt(S/N per sample) channels
        reach = t[:, 4] / 2 + np.abs(t[:, 1]) / 2 + 1.5 + np.minimum(np.sqrt(0.34 * np.maximum(joint, 0) / n_time ** 0.5), 2000)
        keep = _strongest(t[:, 0] - t[:, 1] * half, t[:, 1], reach, joint, n_time)
        keep = keep[(sig[keep] >= conf.threshold) & (np.abs(t[keep, 1]) <= self.max_slope + 0.25)]
        t, zon, zoff, joint, sig, weakly = t[keep], zon[keep], zoff[keep], joint[keep], sig[keep], weakly[keep]
        off_joint = off_joint[keep]
        spread = clean.scatter(t, on)
        out = pd.DataFrame(dict(channel=t[:, 0], slope=t[:, 1], curve=t[:, 2], width=t[:, 4].astype(int)))
        out['sigma'], out['snr'], out['scatter'] = sig / np.maximum(1, 0.9 * spread), joint, spread
        out['is_weak'] = weakly
        for s in range(len(self.epoch)):
            out[f'snr_{s}'] = z[keep][:, s]
        out['rest'] = (zon.sum(axis=1) - zon.max(axis=1)) / np.sqrt(max(len(on) - 1, 1))
        out['steady'] = np.maximum(zon.min(axis=1), 0) / np.maximum(zon.max(axis=1), 1e-9)
        mean_on = np.maximum(zon.mean(axis=1), 1e-9)
        out['off'] = zoff.max(axis=1) if len(off) else 0.0
        out['off_joint'] = off_joint
        ends = np.stack([t[:, 1] * v + t[:, 2] * v * v / 2 for v in
                         (self.epoch.min() - middle[self.ref], self.epoch.max() + n_time - 1 - middle[self.ref], 0.0)])
        out['travel'] = ends.max(axis=0) - ends.min(axis=0)
        out['off_gap'] = self._off_gap(t, hits, shift_of, n_time, mean_on)
        off_level = off_joint / max(len(off), 1) ** 0.5 / mean_on       # mean OFF over mean ON scan
        out['reason'] = np.select([
            out['travel'] < conf.min_travel,
            (out['off'] >= conf.off) & (out['off'] >= conf.off_ratio * mean_on),
            (out['off_joint'] > conf.off_joint) & (off_level > conf.off_joint_ratio),
            out['rest'] < conf.rest,
            out['steady'] < conf.min_steady,
            out['off_gap'] < conf.off_near,
            (out['sigma'] < conf.threshold) | (weakly & (spread > conf.max_scatter)),
        ], ['zero_drift', 'off', 'off_joint', 'rest', 'unsteady', 'off_near', 'scatter'], '')
        if conf.family:
            out.loc[(out['reason'] == '') & (self._family_size(out) >= conf.family), 'reason'] = 'family'
        return out

    @staticmethod
    def _family_size(t: pd.DataFrame, reach: int = 1 << 16) -> np.ndarray:
        """Number of tracks with power in the OFF scans that lie near each track and share its drift.

        One transmitter often gives many lines with the same drift, some of them too weak to show in the
        OFF scans.
        """
        seen = t[t['reason'].isin(['off', 'off_joint', 'off_near'])].sort_values('channel')
        chan, slope = seen['channel'].to_numpy(), seen['slope'].to_numpy()
        lo, hi = np.searchsorted(chan, t['channel'] - reach), np.searchsorted(chan, t['channel'] + reach)
        return np.array([np.sum(np.abs(slope[a:b] - d) < 0.1 + 0.02 * abs(d))
                         for a, b, d in zip(lo, hi, t['slope'])], dtype=int)

    def _off_gap(self, t: np.ndarray, hits: list[pd.DataFrame], shift_of, n_time: int, mean_on: np.ndarray) -> np.ndarray:
        """Distance in channels to the nearest OFF hit of similar drift with a tenth of the ON strength."""
        gap = np.full(len(t), np.inf)
        for s in self.off:
            h = hits[s]
            if not len(h) or not len(t):
                continue
            hd = shift_of(h['drift_rate'].to_numpy()) / (n_time - 1)
            hx = h['gulp_channel_idx'].to_numpy(dtype=float) + hd * (n_time - 1) / 2
            order = np.argsort(hx)
            hx, hd, hs = hx[order], hd[order], h['snr'].to_numpy()[order]
            u = self.epoch[s] + (n_time - 1) / 2 - t[:, 3]
            at, slope = t[:, 0] + t[:, 1] * u + t[:, 2] * u * u / 2, t[:, 1] + t[:, 2] * u
            lo, hi = np.searchsorted(hx, at - self.conf.off_near), np.searchsorted(hx, at + self.conf.off_near)
            for i in range(len(t)):
                j = slice(lo[i], hi[i])
                near = (np.abs(hd[j] - slope[i]) < 0.3 + 0.2 * abs(slope[i])) & (hs[j] > 0.1 * mean_on[i])
                if near.any():
                    gap[i] = min(gap[i], np.abs(hx[j][near] - at[i]).min())
        return gap


def stack_cadence(filenames: list, pipeline_config: dict | str | None = None,
                  pattern: str | Sequence[bool] = 'ABACAD', stack: StackConfig | dict | None = None,
                  gpu_id: int = 0, **overrides) -> StackResult:
    """Search the ON scans of a cadence together (see the module docstring).

    Args:
        filenames (list of str, PathLike or DataArray): Scans in time order, with equal axes and one beam.
        pipeline_config (dict, str, or None): Config of the per-scan search, as for ``find_et_cadence``.
        pattern (str or list): Cadence pattern, as for ``find_et_cadence``.
        stack (StackConfig or dict): Thresholds of the joint search.
        gpu_id (int): GPU to run on.
        **overrides: Config overrides for the per-scan search (``threshold``, ``max_dd``, ``set_values``, ...).

    Returns:
        StackResult: Tracks, control, and per-scan hits.

    Raises:
        ValueError: If there are fewer than two ON scans, several beams, or the scans' axes differ.
    """
    require_cupy('stack_cadence')
    from .pipeline import GulpPipeline, _plan_search, _read_gulp, create_kernel_managers
    from .dedoppler import drift_to_shift
    from .coarse_channel import get_nfpc
    from .io.load_data import load_data
    from .kernels.burst_search import flatten_rows, zero_mean_noise
    from .rfi import n_accumulations
    from .utils import attach_gpu_device

    conf = stack if isinstance(stack, StackConfig) else StackConfig(**(stack or {}))
    on = np.array(parse_cadence(pattern, len(filenames)))
    if on.sum() < 2:
        raise ValueError("stack_cadence needs at least two ON scans; use find_et for a single one")
    config, _, rest = on_off_configs(pipeline_config, None, overrides)
    if rest:
        raise TypeError(f"stack_cadence: unknown arguments {sorted(rest)}")
    attach_gpu_device(gpu_id)

    class ScanPipeline(GulpPipeline):
        """GulpPipeline that keeps a copy of the normalized data from before blanking."""

        def preprocess(self) -> None:
            super().preprocess()
            self.clean = finite(self)

    def finite(p):
        """The data of a pipeline without bad samples and broadband pulses, and with zero-mean noise.

        ``normalize`` already gives the noise a mean of zero. It is set again here because an error of
        only 0.03 would add up to an S/N of 1 along a track of 48 samples at 4 Hz/s.
        """
        x = zero_mean_noise(cp.nan_to_num(p.data_array.data, nan=0, posinf=0, neginf=0), n_acc)
        return (flatten_rows(x, conf.flatten) if conf.flatten else x)[:, 0]

    files = [load_data(f) for f in filenames]
    try:
        first = files[0]
        scans = [Scan.from_data_array(pd.DataFrame(), ds, bool(flag)) for ds, flag in zip(files, on)]
        check_cadence(scans)
        if any(ds.shape != first.shape or abs(s.fch1 - scans[0].fch1) > 1e-3 * abs(s.foff)
               for ds, s in zip(files, scans)) or first.shape[1] != 1:
            raise ValueError("stack_cadence needs scans of one beam with equal numbers of samples and channels")
        nfpc = get_nfpc(first)
        config, gulps = _plan_search(first, config, nfpc if nfpc else first.shape[2], None)
        tsamp, foff = scans[0].tsamp, scans[0].foff * 1e6
        epoch = np.array([(s.tstart - scans[0].tstart) * 86400.0 / tsamp for s in scans])
        f_max = max(abs(scans[0].fch1), abs(scans[0].fch1 + scans[0].foff * scans[0].n_chan))
        accel = EARTH_ACCEL * f_max * 1e6 if conf.max_accel is None else conf.max_accel
        max_slope = config['dedoppler']['max_dd'] * tsamp / abs(foff)
        n_acc, n_time = n_accumulations(first), first.shape[0]
        labels = [on] + ([~on] if conf.control and on.sum() == (~on).sum() else [])
        search = [_GulpStack(o, epoch, max_slope, accel * tsamp ** 2 / abs(foff), conf, n_acc) for o in labels]
        managers = create_kernel_managers()
        found, tables = [[] for _ in labels], [[] for _ in files]

        def shift_of(rate):
            return drift_to_shift(rate, n_time, tsamp, foff)

        with ThreadPoolExecutor(1) as pool:
            def load(g):
                return [_read_gulp(ds, g) for ds in files]
            pending = pool.submit(load, gulps[0])
            for k, gulp in enumerate(gulps):
                data = pending.result()
                pending = pool.submit(load, gulps[k + 1]) if k + 1 < len(gulps) else None
                clean, blanked, hits = [], [], []
                for i, d in enumerate(data):
                    d.data = cp.asarray(d.data)
                    p = ScanPipeline(d, config, kernel_managers=managers)
                    h = p.run()
                    last = h[h['blank_count'] == h['blank_count'].max()] if len(h) else h
                    if len(last):               # the hits of the last iteration are not blanked yet
                        p._blank(last, None)
                    clean.append(p.clean)
                    blanked.append(cp.ascontiguousarray(finite(p)))
                    hits.append(h)
                    tables[i].append(h)
                clean = _Tracks(clean, epoch)
                for s, out in zip(search, found):
                    t = s.search(clean, blanked, hits, shift_of)
                    if len(t):
                        t['channel'] += gulp.start
                        out.append(t)
                del clean, blanked
        for s, t in zip(scans, tables):
            s.hits = pd.concat(t, ignore_index=True)
        results = []
        for s, parts in zip(search, found):
            t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['reason', 'sigma'])
            if len(t):
                # Frequency and drift rate at the start of the first scan
                u = -(epoch[s.ref] + (n_time - 1) / 2)
                t['f_start'] = scans[0].fch1 + scans[0].foff * (t['channel'] + t['slope'] * u + t['curve'] * u * u / 2)
                t['drift_rate'] = (t['slope'] + t['curve'] * u) * foff / tsamp
                t['accel'] = t['curve'] * foff / tsamp ** 2
            results.append(t.sort_values('sigma', ascending=False).reset_index(drop=True))
        if len(results) > 1:
            # Control candidates at least as significant: about as many false ones are expected among the tracks
            c = results[1]
            false = np.sort(c.loc[c['reason'] == '', 'sigma'].to_numpy(dtype=float))
            results[0]['background'] = len(false) - np.searchsorted(false, results[0]['sigma'].to_numpy(dtype=float))
        logger.info(f"stack_cadence: {len(results[0])} tracks, {(results[0]['reason'] == '').sum()} candidates")
        return StackResult(results[0], results[1] if len(results) > 1 else None, scans)
    finally:
        for f, ds in zip(filenames, files):
            if ds is not f:             # a DataArray given by the caller stays open
                ds.close()
