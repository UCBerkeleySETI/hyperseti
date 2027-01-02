"""Shortcuts that must not change results: partial planes, grouped comparisons and transforms."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hyperseti.processing.hitsearch import comb
from hyperseti.processing.hitsearch import merge as merge_module
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.processing.hitsearch import merge_hits

needs_gpu = pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")


def merge_one_by_one(hits: pd.DataFrame, delta_dd: float, duration: float, f_step: float) -> list[int]:
    """The rules in the merge_hits docstring, applied to every pair in turn."""
    drift = np.round(hits['drift_rate'].to_numpy() / delta_dd)
    start = hits['channel_idx'].to_numpy()
    end = start + hits['drift_rate'].to_numpy() * duration / f_step
    box, beam = hits['boxcar_size'].to_numpy(), hits['beam_idx'].to_numpy()
    left, keep = list(np.argsort(-hits['snr'].to_numpy(), kind='stable')), []
    while left:
        a = left.pop(0)
        keep.append(a)

        def dropped(b):
            tol = max(box[a], box[b]) + 1
            d0, d1 = start[b] - start[a], end[b] - end[a]
            closest = 0 if d0 * d1 <= 0 else min(abs(d0), abs(d1))
            return beam[a] == beam[b] and (
                d0 == 0 or (abs(drift[b] - drift[a]) <= tol and abs(d0) <= tol)
                or (box[b] >= 16 and closest <= box[a] + box[b] + 1))
        left = [b for b in left if not dropped(b)]
    return keep


@pytest.mark.parametrize('block, pairs', [(256, 1 << 18), (7, 50)])
def test_merge_hits_follows_its_rules(monkeypatch, block, pairs):
    """Hits compared in blocks are merged as if they were compared one at a time."""
    monkeypatch.setattr(merge_module, 'MERGE_BLOCK', block)
    monkeypatch.setattr(merge_module, 'MERGE_PAIRS', pairs)
    rng = np.random.default_rng(2)
    for n, span in ((2, 10), (150, 400), (300, 20000)):
        hits = pd.DataFrame({
            'drift_rate': rng.integers(-100, 100, n) * 0.01, 'snr': np.round(rng.uniform(10, 40, n), 1),
            'driftrate_idx': 0, 'channel_idx': rng.integers(0, span, n), 'beam_idx': rng.integers(0, 2, n),
            'boxcar_size': 2 ** rng.integers(0, 7, n)})
        merged = merge_hits(hits, use_physical_drift=True, delta_dd=0.01, track_duration=300.0, f_step_hz=-2.8)
        assert merged.index.tolist() == merge_one_by_one(hits, 0.01, 300.0, -2.8)


def test_comb_periods_do_not_depend_on_the_batch(monkeypatch):
    rng = np.random.default_rng(3)
    rows = rng.standard_normal((5, 2**14)).astype('float32')
    rows[1, ::150] += 20
    rows[4, 7::411] += 30
    together = comb._detect_comb_period_batch(rows, 2.8)
    monkeypatch.setattr(comb, 'ACF_BATCH_SAMPLES', 1)       # one row at a time
    assert comb._detect_comb_period_batch(rows, 2.8) == together
    assert [r['is_periodic'] for r in together] == [False, True, False, False, True]


@needs_gpu
@pytest.mark.parametrize('kernel', ['ddsk', 'dedoppler'])
def test_dedoppler_of_some_trials(kernel):
    from hyperseti.processing.dedoppler import dedoppler
    from hyperseti.utils.gpu import cp
    from hyperseti.injection import make_background
    data = make_background(n_chan=2**12, n_beam=2, seed=1)
    data = data.sel({'frequency': slice(0, 2**12)}, space='gpu')
    trials = np.array([0, 3, 4, 5, 40])
    full, some = (dedoppler(data, 2.0, kernel=kernel, **kw) for kw in ({}, {'trials': trials}))
    for a, b in zip(full, some) if kernel == 'ddsk' else [(full, some)]:
        np.testing.assert_array_equal(np.asarray(b.drift_rate), np.asarray(a.drift_rate)[trials])
        np.testing.assert_array_equal(cp.asnumpy(b.data), cp.asnumpy(a.data)[trials])


@needs_gpu
def test_comb_blanking_after_jetsum_computes_few_trials(monkeypatch):
    """The jetsum search needs only the drift trials near those of a comb, and finds the comb as ddsk does."""
    pytest.importorskip('jetsum')
    from hyperseti.config import resolve_config
    from hyperseti.injection import inject_signals, make_background
    from hyperseti.pipeline import GulpPipeline
    data = make_background(n_chan=2**16, seed=1)
    data = inject_signals(data, [{'channel': 5000 + 1000 * i, 'drift_rate': 0.3, 'snr': 80.0} for i in range(40)])
    computed = []
    planes = GulpPipeline._comb_planes
    monkeypatch.setattr(GulpPipeline, '_comb_planes', lambda self, trials: computed.append(trials) or planes(self, trials))
    n_teeth = {}
    for kernel in ('ddsk', 'jetsum'):
        config = resolve_config('standard', kernel=kernel, max_dd=4.0, threshold=15.0, n_blank=2)
        hits = GulpPipeline(data.sel({'frequency': slice(0, 2**16)}, space='gpu'), config).run()
        n_teeth[kernel] = int(hits['comb_n_teeth'].max())
    assert n_teeth['jetsum'] == n_teeth['ddsk'] == 40
    assert computed and max(map(len, computed)) < 20
