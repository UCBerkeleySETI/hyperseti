"""Search for drifting tones that are on for only part of the scan (``hitsearch.burst_search``).

The dedoppler path sum adds the noise of every time sample, also of those in which a tone is off.
The burst score adds only what each sample has above a cut::

    score = sum_t max(z_t - cut, 0) / sqrt(T)

where z_t is the S/N of the path in time sample t, summed over the channels the tone crosses in
that sample. Because the cut is applied to each sample, the score cannot be computed from the
dedoppler plane, so this is a second search over the same drift trials. Only the best trial of
each channel is kept, and scores are converted to the Gaussian sigma of equal false-alarm
probability (see ``hyperseti.significance``) before trials of different smearing are compared.

The idea is from octodrift (MIT licence, Copyright (c) 2026 torlakciksahin); the kernels are not.
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from ..log import get_logger
from ..significance import BURST_CUT, burst_lut, burst_sigma, median_offset
from .kernel_manager import KernelManager, MAX_GRID_YZ, ceil_div

logger = get_logger('hyperseti.hits')

BURST_BLOCK = 256
LUT_SIZE = 512
HITS_PER_BATCH = 4096       # limits the memory of BurstMan.profiles

_module = cp.RawModule(code=r'''
/* Add channels f + k0 .. f + k1 - 1 of x to box[f], so that box becomes the running sum of the
   first k1 channels. Smearing widths are visited in ascending order, so each channel is added once
   per width and the cost does not grow with the square of the largest one. Channels outside the
   band add nothing. x, box: (N_row x F), with one row per time sample and beam. */
extern "C" __global__
void widenKernel(const float* __restrict__ x, float* __restrict__ box,
                 const int k0, const int k1, const int F, const int N_row)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    for (int r = blockIdx.y; r < N_row; r += gridDim.y) {
        const float* __restrict__ row = x + (long long)r * F;
        float s = (k0 > 0) ? box[(long long)r * F + f] : 0.0f;
        for (int k = k0; k < k1 && f + k < F; k++) s += row[f + k];
        box[(long long)r * F + f] = s;
    }
}

/* Burst score of the drift trials that share one smearing width, keeping the best of each channel.
   Sample t of trial j sums the channels from f + start[j, t]. lut holds sigma at scores evenly
   spaced in log2(score) from 2^-2 to 2^20.
   box: (T x B x F); start: (N_trial x T); index: (N_trial), position in the full drift grid;
   best, best_trial: (B x F), updated in place. */
extern "C" __global__
void burstKernel(const float* __restrict__ box, const int* __restrict__ start,
                 const int* __restrict__ index, const float* __restrict__ lut,
                 float* __restrict__ best, int* __restrict__ best_trial,
                 const float scale, const float cut, const int n_lut,
                 const int N_trial, const int T, const int B, const int F)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (f >= F) return;

    float top = 0.0f;
    int arg = -1;
    for (int j = 0; j < N_trial; j++) {
        float s = 0.0f;
        for (int t = 0; t < T; t++) {
            const int c = f + start[j * T + t];
            if (c < 0 || c >= F) continue;
            // Blanked samples are zero, so they stay below the cut
            s += fmaxf(box[((long long)t * B + b) * F + c] * scale - cut, 0.0f);
        }
        if (s > top) { top = s; arg = j; }
    }
    // The score rises with sigma at one width, so only the best trial needs the table
    top *= rsqrtf((float)T);
    if (arg < 0 || top <= 0.25f) return;
    const float u = fminf((log2f(top) + 2.0f) * (float)(n_lut - 1) / 22.0f, n_lut - 1.001f);
    const int i = (int)u;
    const float sigma = lut[i] + (lut[i + 1] - lut[i]) * (u - i);
    const long long o = (long long)b * F + f;
    if (sigma > best[o]) { best[o] = sigma; best_trial[o] = index[arg]; }
}
''')


def smear_width(shifts: np.ndarray, n_time: int) -> np.ndarray:
    """Channels to sum in each time sample for a tone of each total shift: |shift| per sample, rounded down, plus one.

    A tone also covers part of the channels at both ends of its path through a sample. This width
    keeps at least 90% of the S/N of an ideal filter at any drift rate. (Rounding down keeps 77%
    just below two channels per sample.)
    """
    per_step = np.abs(np.asarray(shifts, dtype='float64')) / max(n_time - 1, 1)
    return np.floor(per_step + 1e-9).astype('int32') + 1


def box_starts(shifts: np.ndarray, n_time: int) -> np.ndarray:
    """First channel of the box of each trial and time sample, relative to the start of the path.

    The box is centred on the straight drift line, not on the rounded path, because an even
    number of channels has its centre between two of them.

    Returns:
        np.ndarray: int32, shape (N_trial, N_time).
    """
    shifts = np.asarray(shifts, dtype='float64')[:, None]
    centre = shifts * np.arange(n_time) / max(n_time - 1, 1)
    offset = centre - (smear_width(shifts, n_time) - 1) / 2
    # Half away from zero, as drift_offsets, so that opposite drift rates get mirrored paths
    return (np.sign(offset) * np.floor(np.abs(offset) + 0.5)).astype('int32')


def zero_mean_noise(x: cp.ndarray, n_acc: float) -> cp.ndarray:
    """Shift normalized data so that the noise has a mean of zero (see ``significance.median_offset``).

    The mean of each beam is taken to be its median plus the offset expected for gamma-distributed
    noise, because interference would bias a mean. Samples that are exactly zero are blanked ones, and
    stay zero.

    Args:
        x (cp.ndarray): Data (N_time, N_beam, N_chan), finite.
        n_acc (float): Accumulations per pixel.

    Returns:
        cp.ndarray: A shifted copy.
    """
    some = x[:, :, ::16]                # enough for an error of 0.01 even in short gulps
    level = cp.median(cp.moveaxis(some, 1, 0).reshape(x.shape[1], -1), axis=1) + median_offset(n_acc)
    return cp.where(x == 0, x, x - level[None, :, None].astype(x.dtype))


def flatten_rows(x: cp.ndarray, block: int, max_level: float = 0.6, max_spread: float = 1.5) -> cp.ndarray:
    """Take out broadband changes of level or spread that last for single time samples.

    The burst score counts exactly such samples, so broadband pulses would give a hit on every track
    that crosses them. The median and spread of ``block`` channels in one time sample are compared
    with the median over time of the same block. Where they differ by much more than noise can cause
    (0.6 is 5 sigma of the median of 128 channels), the block is shifted and scaled back. No sample is masked, and
    a tone narrower than about half a block does not change its median.

    Args:
        x (cp.ndarray): Normalized data (N_time, N_beam, N_chan). Not modified.
        block (int): Channels per block. A shorter block at the end of the band is left as it is.
        max_level (float): Largest change of the median to leave alone, in units of the noise.
        max_spread (float): The same for the ratio of the spread.

    Returns:
        cp.ndarray: The data, or a corrected copy.
    """
    n_time, n_beam, n_chan = x.shape
    n = n_chan // block
    if n == 0 or n_time < 2:
        return x
    y = x[:, :, :n * block].reshape(n_time, n_beam, n, block)
    mid = cp.median(y, axis=3)
    spread = 1.4826 * cp.median(cp.abs(y - mid[..., None]), axis=3)
    base, usual = cp.median(mid, axis=0), cp.maximum(cp.median(spread, axis=0), 1)
    bad = (cp.abs(mid - base) > max_level * usual) | (spread > max_spread * usual)
    t, b, c = cp.nonzero(bad)
    if not len(t):
        return x
    out = x.copy()
    z = y[t, b, c]
    new = (z - mid[t, b, c][:, None]) * (usual[b, c] / cp.maximum(spread[t, b, c], usual[b, c]))[:, None]
    new += base[b, c][:, None]
    chan = c[:, None] * block + cp.arange(block)
    out[t[:, None], b[:, None], chan] = cp.where(z == 0, 0, new).astype(out.dtype)       # blanked samples stay zero
    return out


class BurstMan(KernelManager):
    """Kernel manager for the burst search."""

    def __init__(self) -> None:
        """Create the manager; dimensions are set by the first ``init()`` call."""
        super().__init__('BurstMan')
        self._key = None

    def init(self, shape: tuple[int, int, int], shifts: np.ndarray, n_acc: int, cut: float = BURST_CUT) -> None:
        """Plan the search for one shape of gulp. A call with the same arguments does nothing.

        Args:
            shape (tuple): (N_time, N_beam, N_chan).
            shifts (np.ndarray): Total channel shift of each drift trial.
            n_acc (int): Accumulations per pixel (``rfi.n_accumulations``).
            cut (float): Level above which a time sample counts, in units of its noise.

        Raises:
            RuntimeError: If the number of beams exceeds the CUDA grid limit.
        """
        n_time, n_beam, n_chan = shape
        shifts = np.asarray(shifts, dtype='int64')
        key = (tuple(shape), shifts.tobytes(), int(n_acc), float(cut))
        if key == self._key:
            return
        if n_beam > MAX_GRID_YZ:
            raise RuntimeError(f"BurstMan: N_beam={n_beam} exceeds CUDA grid limit ({MAX_GRID_YZ})")
        self.free()
        self._key = key
        self.shape, self.n_acc, self.cut = tuple(shape), int(n_acc), float(cut)
        self.width, self.start = smear_width(shifts, n_time), box_starts(shifts, n_time)
        self.workspace.update(
            box=cp.empty(shape, dtype=cp.float32),
            best=cp.empty((n_beam, n_chan), dtype=cp.float32),
            trial=cp.empty((n_beam, n_chan), dtype=cp.int32),
        )
        # Trials grouped by smearing width, in ascending order
        self._groups = []
        for w in np.unique(self.width):
            idx = np.flatnonzero(self.width == w)
            self._groups.append((
                int(w), len(idx), cp.asarray(self.start[idx]), cp.asarray(idx.astype('int32')),
                cp.asarray(burst_lut(self.n_acc * int(w), n_time, self.cut, LUT_SIZE)),
            ))
        self._block = (BURST_BLOCK, 1)
        self._grid = (ceil_div(n_chan, BURST_BLOCK), int(n_beam))

    def free(self) -> None:
        """Drop the plan and the workspace buffers."""
        self._key, self._groups = None, []
        super().free()

    def execute(self, data: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
        """Best burst significance over all drift trials, for each channel.

        Args:
            data (cp.ndarray): Normalized data (N_time, N_beam, N_chan) with blanked samples set to
                zero and no NaN.

        Returns:
            (cp.ndarray, cp.ndarray): Sigma (float32, 0 where no sample exceeds the cut) and index
            of the best trial (int32), shape (N_beam, N_chan). Buffers reused by the next call.

        Raises:
            RuntimeError: If the shape of the data does not match ``init()``.
        """
        if self._key is None or data.shape != self.shape:
            raise RuntimeError("BurstMan.init() must be called with the shape of the data first")
        n_time, n_beam, n_chan = self.shape
        x = cp.ascontiguousarray(data, dtype=cp.float32)
        ws = self.workspace
        ws['best'].fill(0)
        ws['trial'].fill(0)
        widen, burst = _module.get_function('widenKernel'), _module.get_function('burstKernel')
        n_row, done = n_time * n_beam, 0
        for w, n_trial, start, index, lut in self._groups:
            widen((self._grid[0], min(n_row, MAX_GRID_YZ)), self._block,
                  (x, ws['box'], np.int32(done), np.int32(w), np.int32(n_chan), np.int32(n_row)))
            done = w
            burst(self._grid, self._block,
                  (ws['box'], start, index, lut, ws['best'], ws['trial'], np.float32(w ** -0.5),
                   np.float32(self.cut), np.int32(LUT_SIZE), np.int32(n_trial), np.int32(n_time),
                   np.int32(n_beam), np.int32(n_chan)))
        return ws['best'], ws['trial']

    def profiles(self, data: cp.ndarray, trial: np.ndarray, beam: np.ndarray, channel: np.ndarray) -> np.ndarray:
        """S/N of each hit in every time sample, summed over the channels its drift rate crosses.

        Args:
            data (cp.ndarray): As in ``execute()``.
            trial, beam, channel (np.ndarray): Drift trial, beam and start channel of each hit.

        Returns:
            np.ndarray: float32, shape (N_hit, N_time).
        """
        n_time, _, n_chan = self.shape
        out = np.empty((len(trial), n_time), dtype='float32')
        k = cp.arange(int(self.width.max()))
        t = cp.arange(n_time)[None, :, None]
        for i in range(0, len(trial), HITS_PER_BATCH):
            sel = slice(i, i + HITS_PER_BATCH)
            width = cp.asarray(self.width[trial[sel]])[:, None, None]
            chan = (cp.asarray(channel[sel]).astype(cp.int64)[:, None] + cp.asarray(self.start[trial[sel]]))[:, :, None] + k
            use = (k < width) & (chan >= 0) & (chan < n_chan)
            x = data[t, cp.asarray(beam[sel])[:, None, None], cp.clip(chan, 0, n_chan - 1)]
            out[sel] = cp.asnumpy((x * use).sum(axis=2) / cp.sqrt(width[:, :, 0]))
        return out

    def score_sigma(self, profile: np.ndarray, trial: np.ndarray) -> np.ndarray:
        """Burst significance of path profiles from ``profiles()``: what ``execute()`` gives, on the CPU."""
        score = np.maximum(profile - self.cut, 0).sum(axis=1) / np.sqrt(self.shape[0])
        out = np.empty(len(score))
        for w in np.unique(self.width[trial]):
            sel = self.width[trial] == w
            out[sel] = burst_sigma(score[sel], self.n_acc * int(w), self.shape[0], self.cut)
        return out
