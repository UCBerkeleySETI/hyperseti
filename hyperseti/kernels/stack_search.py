"""Search for tones along tracks that run through several scans of a cadence (``cadence_stack``).

The S/N of a tone in N scans adds up to sqrt(N) times that of one scan, but only along a track that
is right over the whole cadence. A dedoppler plane of one scan samples the drift rate far too
coarsely for that, but each of its trials is good for one scan. A joint track is therefore built from one trial
of each scan, with the shifts between the scans given by a drift rate on a finer grid and a drift
acceleration::

    joint[f] = sum_s plane_s[trial_s, f + shift_s] / sqrt(N)

Planes are made for a few drift trials at a time (those that share a smearing width and a sign), so
the memory does not depend on the drift range.

Adding dedoppler planes along cadence-long tracks relative to the middle ON scan, and the lower
limit on the S/N of each scan, follow octodrift (MIT licence, Copyright (c) 2026 torlakciksahin);
the kernels are not octodrift's.
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from ..significance import sum_sigma
from .burst_search import BURST_BLOCK, _module as _burst_module, box_starts, smear_width
from .kernel_manager import KernelManager, ceil_div

_module = cp.RawModule(code=r'''
/* Path sums of the trials of one scan. box: (T x F), running sums over the smearing width;
   start: (N_trial x T), channel of each box relative to the start of the path. */
extern "C" __global__
void pathKernel(const float* __restrict__ box, const int* __restrict__ start,
                float* __restrict__ plane, const float scale, const int N_trial, const int T, const int F)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    for (int j = blockIdx.y; j < N_trial; j += gridDim.y) {
        float s = 0.0f;
        for (int t = 0; t < T; t++) {
            const int c = f + start[j * T + t];
            if (c >= 0 && c < F) s += box[(long long)t * F + c];
        }
        plane[(long long)j * F + f] = s * scale;
    }
}

/* Best joint track through each channel of the reference scan.
   planes: pointers to one plane per scan, the reference scan first, each (N_trial + 2 * pad) x F;
   dtrial: (N_combo x N_other), drift trial of the other scans relative to that of the reference;
   shift: (N_trial x N_combo x N_other), channel shift between the paths;
   best, arg: (F), updated in place. arg = (first + j) * N_combo + combo.
   A track counts only if every scan reaches `least`. Most tracks fail that in the reference scan
   already, which saves most of the work. */
extern "C" __global__
void stackKernel(const float* const* __restrict__ planes, const int* __restrict__ dtrial,
                 const int* __restrict__ shift, float* __restrict__ best, int* __restrict__ arg,
                 const float least, const int first, const int pad, const int N_trial, const int N_combo,
                 const int N_other, const int F)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    float top = best[f];
    int at = arg[f];
    for (int j = 0; j < N_trial; j++) {
        const float s0 = planes[0][(long long)(j + pad) * F + f];
        if (!(s0 >= least)) continue;
        for (int c = 0; c < N_combo; c++) {
            float s = s0;
            for (int o = 0; o < N_other; o++) {
                const int x = f + shift[(j * N_combo + c) * N_other + o];
                const float v = (x >= 0 && x < F) ?
                    planes[o + 1][(long long)(j + pad + dtrial[c * N_other + o]) * F + x] : -1e30f;
                s += v >= least ? v : -1e30f;
            }
            if (s > top) { top = s; at = (first + j) * N_combo + c; }
        }
    }
    best[f] = top; arg[f] = at;
}
''')


class StackMan(KernelManager):
    """Joint search of several scans with equal time and frequency axes.

    Args of ``init``: number of channels ``n_chan`` and time samples ``n_time`` of a scan; ``epoch``,
    start of each scan in time samples relative to the reference scan (whose entry is 0);
    ``max_slope`` in channels per sample; ``max_accel`` in channels per sample squared; ``n_acc``.
    """

    def __init__(self) -> None:
        """Create the manager; dimensions are set by the first ``init()`` call."""
        super().__init__('StackMan')
        self._key = None

    def init(self, n_chan: int, n_time: int, epoch: np.ndarray, max_slope: float, max_accel: float,
             n_acc: int) -> None:
        """Plan the search (see the class docstring). A call with the same arguments does nothing."""
        epoch = np.asarray(epoch, dtype='float64')
        key = (n_chan, n_time, tuple(epoch), max_slope, max_accel, n_acc)
        if key == self._key:
            return
        self.free()
        self._key = key
        self.n_chan, self.n_time, self.n_acc = n_chan, n_time, n_acc
        self.ref = int(np.flatnonzero(epoch == 0)[0])
        self.order = [self.ref] + [s for s in range(len(epoch)) if s != self.ref]
        others = epoch[self.order[1:]]
        self.lever = np.abs(epoch).max() + n_time / 2
        # Drift corrections and accelerations that move the track by up to one channel at the end
        # of the lever arm; the corrections span the distance between two trials of one scan
        last = n_time - 1
        n_d = int(np.ceil(self.lever / 2 / last))
        n_a = max(int(np.ceil(0.5 * max_accel * self.lever ** 2 - 0.5)), 0)
        dd, aa = np.meshgrid(np.arange(-n_d, n_d + 1) / self.lever, 2 * np.arange(-n_a, n_a + 1) / self.lever ** 2,
                             indexing='ij')
        self.dd, self.aa = dd.ravel(), aa.ravel()
        self.dtrial = np.rint((self.dd[:, None] + self.aa[:, None] * others) * last).astype('int32')
        self.pad = int(np.abs(self.dtrial).max(initial=0))

        top = int(np.ceil(max_slope * last))
        self.trials = np.arange(-top, top + 1)      # total shift of each trial in channels, one apart
        width = smear_width(self.trials, n_time)
        self._runs = []
        for w in np.unique(width):
            for idx in (np.flatnonzero((width == w) & (self.trials < 0)), np.flatnonzero((width == w) & (self.trials >= 0))):
                if not len(idx):
                    continue
                slope = self.trials[idx][:, None, None] / last
                turn = slope + self.dd[:, None]
                q = (self.trials[idx][:, None, None] + self.dtrial) / last      # slope of the trial of the other scan
                # Position of the joint track in the middle of the other scan, and from there back
                # to the start of the path that is used
                a = self.aa[:, None]
                shift = slope * last / 2 + turn * others + 0.5 * a * others ** 2 - q * last / 2
                near = np.arange(self.trials[idx[0]] - self.pad, self.trials[idx[-1]] + self.pad + 1)
                self._runs.append((int(w), int(idx[0]), len(idx), cp.asarray(self._starts(near, int(w))), len(near),
                                   cp.asarray(np.rint(shift).astype('int32'))))
        self._dtrial = cp.asarray(self.dtrial)
        longest = max(r[4] for r in self._runs)
        n = len(epoch)
        self.workspace.update(
            box=cp.empty((n, n_time, n_chan), dtype=cp.float32),
            plane=cp.empty((n, longest, n_chan), dtype=cp.float32),
            top=cp.empty(n_chan, dtype=cp.float32), arg=cp.empty(n_chan, dtype=cp.int32),
            best=cp.empty(n_chan, dtype=cp.float32), track=cp.empty(n_chan, dtype=cp.int32),
        )
        plane = self.workspace['plane']
        self._planes = cp.asarray(np.array([plane[i].data.ptr for i in range(n)], dtype='uint64'))
        # Significance at evenly spaced S/N, for each smearing width
        self._snr = np.linspace(0, 200, 4001)
        self._sigma = {int(w): cp.asarray(sum_sigma(self._snr, n_acc, n * n_time * int(w)), dtype=cp.float32)
                       for w in np.unique(width)}

    def _starts(self, trials: np.ndarray, width: int) -> np.ndarray:
        """``box_starts`` with one width for all trials: the scans of a joint track use the same filter."""
        starts = box_starts(trials, self.n_time)
        if (smear_width(trials, self.n_time) != width).any():
            offset = trials[:, None] * np.arange(self.n_time) / (self.n_time - 1) - (width - 1) / 2
            starts = (np.sign(offset) * np.floor(np.abs(offset) + 0.5)).astype('int32')
        return starts

    def free(self) -> None:
        """Drop the plan and the workspace buffers."""
        self._key, self._runs = None, []
        super().free()

    def execute(self, scans: list[cp.ndarray], least: float) -> tuple[cp.ndarray, cp.ndarray]:
        """Best joint track through each channel of the reference scan.

        Args:
            scans (list): Normalized data of each scan (N_time, N_chan), float32, no NaN.
            least (float): Lowest S/N that every single scan must reach.

        Returns:
            (cp.ndarray, cp.ndarray): Equivalent sigma (single trial; 0 if there is no track) and the
            index of the track, for ``tracks()``. Buffers reused by the next call.
        """
        ws, F, T = self.workspace, self.n_chan, self.n_time
        ws['best'].fill(0)
        ws['track'].fill(-1)
        widen = _burst_module.get_function('widenKernel')
        path, stack = _module.get_function('pathKernel'), _module.get_function('stackKernel')
        grid, block, done, norm = ceil_div(F, BURST_BLOCK), (BURST_BLOCK, 1), 0, len(scans) ** -0.5
        for w, first, n_trial, start, n_near, shift in self._runs:
            for i, s in enumerate(self.order):
                box = ws['box'][i]
                if w != done:
                    widen((grid, T), block, (scans[s], box, np.int32(done), np.int32(w), np.int32(F), np.int32(T)))
                path((grid, n_near), block, (box, start, ws['plane'][i], np.float32((w * T) ** -0.5),
                                             np.int32(n_near), np.int32(T), np.int32(F)))
            done = w
            ws['top'].fill(0)
            ws['arg'].fill(-1)
            stack((grid,), (BURST_BLOCK,), (
                self._planes, self._dtrial, shift, ws['top'], ws['arg'], np.float32(least), np.int32(first),
                np.int32(self.pad), np.int32(n_trial), np.int32(len(self.dd)), np.int32(len(scans) - 1), np.int32(F)))
            u = cp.minimum(ws['top'] * norm * 20, 3999.0)
            i = u.astype(cp.int32)
            lut = self._sigma[w]
            sigma = cp.where(ws['arg'] >= 0, lut[i] + (lut[i + 1] - lut[i]) * (u - i), 0)
            up = sigma > ws['best']
            ws['best'][...] = cp.where(up, sigma, ws['best'])
            ws['track'][...] = cp.where(up, ws['arg'], ws['track'])
        return ws['best'], ws['track']

    def tracks(self, channel: np.ndarray, track: np.ndarray) -> tuple[np.ndarray, ...]:
        """Channel at the start of the reference scan, slope there, and acceleration, of ``execute()`` tracks.

        The drift correction turns the track about the middle of the reference path.
        """
        j, c = np.divmod(np.asarray(track), len(self.dd))
        half = (self.n_time - 1) / 2
        slope = self.trials[j] / (self.n_time - 1)
        d, a = slope + self.dd[c], self.aa[c]
        return channel + half * slope - half * d, d, a
