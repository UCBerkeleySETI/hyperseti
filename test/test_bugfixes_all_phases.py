"""Regression tests for Phase 1–3 bug fixes (Bugs #1 through #16)."""
import os
import struct
import cupy as cp
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import Angle
from astropy.time import Time

from hyperseti.processing.preprocess import blank_edges, edge_channel_mask, remove_dc_spike
from hyperseti.cadence import HDBSCANEventSearch, Scan, SeticoreEventSearch
from hyperseti.observation.coarse_channel import check_gulp_size
from hyperseti.core.data_array import from_metadata
from hyperseti.processing.dedoppler import apply_boxcar_drift, dedoppler, dedoppler_simple
from hyperseti.utils.filter import apply_boxcar
from hyperseti.processing.dedoppler import dedoppler_cpu as _dedoppler_stamp_cpu
from hyperseti.viz import HitBrowser
from hyperseti.io import from_fil
from hyperseti.kernels.peak_finder import filter_adjacent_hits
from hyperseti.processing.preprocess import moving_average_bandpass, normalize
from hyperseti.pipeline import GulpPipeline
from hyperseti.processing.preprocess import block_sk
from hyperseti.processing.hitsearch import hit_features
from hyperseti.thirdparty import sigproc
from hyperseti.cli.tsdat import write_tophit_line


DF, DT = 2.79, 18.0


def _make_da(data, attrs=None, df=DF, dt=DT, on_gpu=True):
    md = {
        'frequency_start': 1000.0 * u.MHz,
        'time_start': Time('2025-01-01T00:00:00'),
        'time_step': dt * u.s,
        'frequency_step': df * u.Hz,
        'dims': ('time', 'beam_id', 'frequency'),
    }
    arr = cp.asarray(data, dtype='float32') if on_gpu else np.asarray(data, dtype='float32')
    da = from_metadata(arr, md)
    da.attrs.update({'name': 'test', 'source': 'SYNTH'})
    if attrs:
        da.attrs.update(attrs)
    return da


def _chi2_noise(T=16, B=1, F=8192, mean=100.0, seed=0):
    rng = np.random.default_rng(seed)
    n_acc = max(1, int(round(2.0 * DT * abs(DF))))
    return (mean * (1.0 + rng.normal(0.0, 1.0, (T, B, F)) / np.sqrt(n_acc))).astype('float32')


# --- Bug #1: apply_boxcar & apply_boxcar_drift edge reflection ---
def test_bug01_apply_boxcar_and_drift_no_edge_noise_inflation():
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 1.0, (2000, 1, 256)).astype('float32')

    # Short-circuit for boxcar_size <= 1 returns the identical object
    assert apply_boxcar(noise, boxcar_size=1, axis=2, mode='gaussian') is noise

    out_cpu = apply_boxcar(noise.copy(), boxcar_size=64, axis=2, mode='gaussian')
    out_gpu = cp.asnumpy(apply_boxcar(cp.asarray(noise), boxcar_size=64, axis=2, mode='gaussian'))
    for out in (out_cpu, out_gpu):
        for ch in (0, 1, 31, 128, -1):
            std = float(np.std(out[:, 0, ch]))
            assert 0.90 <= std <= 1.10, f"edge ch {ch} std={std:.4f}"

    # apply_boxcar_drift delegates to constant-padded apply_boxcar
    md = {
        'frequency_start': 1000.0 * u.MHz,
        'time_start': Time('2025-01-01T00:00:00'),
        'time_step': 1.0 * u.s,
        'frequency_step': 1.0 * u.Hz,
        'dims': ('drift_rate', 'beam_id', 'frequency'),
    }
    dd = from_metadata(cp.asarray(rng.normal(0.0, 1.0, (3, 1, 256)).astype('float32')), md)
    dd.scales['drift_rate'] = from_metadata(
        cp.zeros((1, 1, 1)), {
            'frequency_start': 1000.0 * u.MHz, 'time_start': Time('2025-01-01T00:00:00'),
            'time_step': 1.0 * u.s, 'frequency_step': 1.0 * u.Hz,
            'dims': ('time', 'beam_id', 'frequency'),
        }
    ).scales['time']
    from hyperseti.core.dimension_scale import ArrayBasedDimensionScale
    dd.scales['drift_rate'] = ArrayBasedDimensionScale('drift_rate', np.array([0.0, 16.0, 32.0]), 'Hz/s')
    dd.attrs['integration_time'] = 16.0 * u.s
    dd.attrs['n_integration'] = 16
    apply_boxcar_drift(dd)
    arr = cp.asnumpy(dd.data)
    assert 0.7 < float(np.std(arr[2, 0, :64])) < 1.25


# --- Bug #2: moving_average_bandpass sloped PFB edge detrending & dead bp ---
def test_bug02_moving_average_bandpass_sloped_pfb_edges():
    n = 4096
    x = np.linspace(0.0, 1.0, n, dtype='float64')
    ramp = 1e6 + 5e5 * x
    bp_cpu = moving_average_bandpass(ramp, window=625)
    rel_err = np.max(np.abs(bp_cpu - ramp) / ramp)
    assert rel_err < 1e-3, f"max rel_err={rel_err}"

    # Noisy sloped spectrum normalized with moving_average keeps integrated edge boxcar unbiased
    rng = np.random.default_rng(2)
    T = 16
    base = (1e6 + 5e5 * np.linspace(0.0, 1.0, 8192)).astype('float32')
    n_acc = max(1, int(round(2.0 * DT * DF)))
    data = (base[None, None, :] * (1.0 + rng.normal(0.0, 1.0, (T, 1, 8192)) / np.sqrt(n_acc))).astype('float32')
    da = _make_da(data)
    da = normalize(da, bandpass='moving_average', bandpass_window=625, noise='mad')
    spec_norm = cp.asnumpy(da.data.mean(axis=0)[0]) * np.sqrt(T)
    bx = apply_boxcar(spec_norm[None, :], boxcar_size=512, axis=1, mode='gaussian')[0]
    assert np.max(np.abs(bx[:64])) < 4.5
    assert np.max(np.abs(bx[-64:])) < 4.5

    # Non-positive / dead bandpass channels zero rel rather than creating a -1/spread cliff
    dead = _chi2_noise(T=16, F=2048, mean=100.0, seed=3)
    dead[:, 0, :128] = np.linspace(-20.0, 20.0, 128, dtype='float32')[None, None, :]
    da_dead = _make_da(dead)
    da_dead = normalize(da_dead, bandpass='moving_average', bandpass_window=64)
    out = cp.asnumpy(da_dead.data)
    assert np.allclose(out[:, 0, :32], 0.0, atol=1e-5)


# --- Bug #3: preprocess ordering, DC spike on foff > 0, and coarse_only blank_edges ---
def test_bug03_preprocess_mask_ordering_dc_and_coarse_edges():
    nfpc = 1024
    # Reversed frequency axis (foff > 0) with DC spike at nfpc // 2 - 1 = 511
    raw = _chi2_noise(T=8, F=2048, mean=100.0, seed=4)
    raw[:, :, 511] *= 200.0
    raw[:, :, 1024 + 511] *= 200.0
    da_rev = _make_da(raw, attrs={'nfpc': nfpc}, df=+DF)
    remove_dc_spike(da_rev, n_chan=1, n_avg=4)
    out_rev = cp.asnumpy(da_rev.data)
    assert out_rev[:, 0, 511].mean() < 200.0
    assert out_rev[:, 0, 1024 + 511].mean() < 200.0

    # coarse_only edge masking leaves interior gulp seam [255, 256] untouched
    big = _chi2_noise(T=16, F=1024, mean=100.0, seed=5)
    slope = np.linspace(0.2, 1.0, 1024, dtype='float32')
    big *= slope[None, None, :]
    big[:, :, 512] = 60000.0  # strong DC spike at channel 0 of gulp 2 (when gulp_size=256)
    da_full = _make_da(big, attrs={'nfpc': 1024})
    gulp2 = da_full.sel({'frequency': slice(512, 768)}, space='gpu')
    m = cp.asnumpy(edge_channel_mask(gulp2, n_chan=16, coarse_only=True))
    assert not np.any(m)

    gulp0 = da_full.sel({'frequency': slice(0, 256)}, space='gpu')
    m0 = cp.asnumpy(edge_channel_mask(gulp0, n_chan=16, coarse_only=True))
    assert np.all(m0[:16]) and not np.any(m0[16:])

    cfg = {
        'preprocess': {
            'preflag': {'enabled': True, 'edges': {'n_chan': 16, 'mode': 'coarse'}},
            'dc_spike': {'enabled': True},
            'flagging': {'enabled': False},
            'normalize': {
                'enabled': True,
                'bandpass': {'enabled': True, 'method': 'moving_average', 'moving_average': {'window_size': 64}},
            },
            'block_sk': {'enabled': True, 'n_chan_subband': 128},
        },
        'dedoppler': {'max_dd': 1.0, 'plan': 'optimal', 'kernel': 'dedoppler'},
        'hitsearch': {'threshold': 20.0, 'iterative_blanking': {'enabled': False}},
    }
    pipe = GulpPipeline(gulp2, cfg)
    pipe.run()
    # DC spike at gulp2[0] removed before normalize, no false broadband flags triggered
    assert not pipe.blk['bb_flag'].any()


# --- Bug #4: dedoppler edge n_valid normalization + CPU stamp parity ---
def test_bug04_dedoppler_edge_n_valid_and_cpu_stamp_parity():
    T, F = 16, 256
    data = np.zeros((T, 1, F), dtype='float32')
    # Signal starts at ch=4 and drifts -1 ch/timestep: valid at t=0..4? Wait: drift -0.5 ch/s
    # With -0.5 Hz/s and df=1 Hz, dt=1 s: chan(t) = 4 - round(8 * t / 16) -> hits edge at t=8..9 (8..9 valid samples)
    shift = -8
    for t in range(T):
        c = 4 - (abs(shift) * t + T // 2) // T
        if 0 <= c < F:
            data[t, 0, c] = 5.0
    da = _make_da(data, df=1.0, dt=1.0)
    dd, sk = dedoppler(da, max_dd=1.0, plan='optimal', kernel='ddsk')
    dd_np = cp.asnumpy(dd.data)
    sk_np = cp.asnumpy(sk.data)
    dr_idx = int(np.argmin(np.abs(np.asarray(dd.drift_rate) - (-0.5))))
    n_val = sum(1 for t in range(T) if 4 - (8 * t + 8) // 16 >= 0)
    assert n_val >= 8
    assert np.isclose(dd_np[dr_idx, 0, 4], 5.0 * np.sqrt(n_val), rtol=1e-4)

    # Paths with < min_valid samples (e.g. start ch=1 with drift -16 -> 1..2 valid < 8) are suppressed
    assert dd_np[0, 0, 0] == 0.0

    # CPU stamp matches GPU dedoppler and ddsk at edges (including preprocess sk_offset)
    noise = _chi2_noise(T=16, F=256, mean=100.0, seed=6)
    noise[0:9, 0, 4] += 5.0
    da_norm_gpu = normalize(_make_da(noise.copy()))
    dd_g, sk_g = dedoppler(da_norm_gpu, max_dd=1.0, plan='optimal', kernel='ddsk')
    da_norm_cpu = _make_da(cp.asnumpy(da_norm_gpu.data), on_gpu=False)
    da_norm_cpu.attrs['preprocess'] = {
        k: cp.asnumpy(v) if isinstance(v, cp.ndarray) else v
        for k, v in da_norm_gpu.attrs['preprocess'].items()
    }
    dd_c, sk_c = _dedoppler_stamp_cpu(da_norm_cpu, max_dd=1.0, kernel='ddsk')
    assert np.allclose(dd_c.data, cp.asnumpy(dd_g.data), atol=1e-4)
    finite = np.isfinite(cp.asnumpy(sk_g.data))
    assert np.allclose(sk_c.data[finite], cp.asnumpy(sk_g.data)[finite], rtol=1e-4, atol=1e-4)


# --- Bug #5: iterate_through_data trailing gulp & check_gulp_size ---
def test_bug05_iterate_through_data_exact_slices_and_gulp_count():
    da = _make_da(np.zeros((4, 1, 1000), dtype='float32'), on_gpu=False)
    chunks = list(da.iterate_through_data({'frequency': 600}, overlap={'frequency': 200}, space='cpu'))
    assert [c.slice_info[-1] for c in chunks] == [slice(0, 600), slice(400, 1000)]

    with pytest.raises(ValueError, match="Overlap"):
        list(da.iterate_through_data({'frequency': 400}, overlap={'frequency': 400}, space='cpu'))

    check_gulp_size(1024, 512, 2048, n_overlap=0)


# --- Bug #6: block_sk tail subband & negative level guard ---
def test_bug06_block_sk_tail_subband_and_negative_level():
    F = 8192 + 1000
    x = _chi2_noise(T=16, F=F, mean=100.0, seed=7)
    rng = np.random.default_rng(8)
    # Put broadband RFI spectral modulation in the trailing 1000-channel segment (> 8192)
    x[:, :, 8192:] *= (1.0 + 0.35 * rng.normal(0.0, 1.0, (1, 1, 1000))).astype('float32')
    da = normalize(_make_da(x), bandpass='moving_average', bandpass_window=256, noise='mad')
    blk = block_sk(da, n_chan_subband=8192, n_dilate=0)
    assert blk['blk_sk'].shape == (1, 2)
    assert blk['bb_flag'][0, 1]

    hits = pd.DataFrame({'gulp_channel_idx': [100, 9000], 'beam_idx': [0, 0],
                         'drift_rate': [0.0, 0.0], 'snr': [20.0, 20.0]})
    out_hits = hit_features(hits, da, blk=blk)
    assert not bool(out_hits['in_bb_segment'].iloc[0])
    assert bool(out_hits['in_bb_segment'].iloc[1])

    # Negative level at edge must not trigger false broadband flag
    clean = normalize(_make_da(_chi2_noise(T=16, F=8192, mean=100.0, seed=9)), bandpass='poly', poly_fit=1)
    clean.attrs['preprocess']['level'][0, :16] = -10.0
    blk_clean = block_sk(clean, n_chan_subband=4096, n_dilate=0)
    assert not blk_clean['bb_flag'].any()


# --- Bug #7: HitBrowser.extract_hit edges, multi-beam, and moving_average ---
def test_bug07_hit_browser_extract_hit_edges_multibeam_and_ma():
    # Edge cutout + multi-beam distinct stats (poly fit)
    T, F = 8, 512
    rng = np.random.default_rng(10)
    raw = np.empty((T, 2, F), dtype='float32')
    raw[:, 0, :] = 100.0 + rng.normal(0.0, 1.0, (T, F))
    raw[:, 1, :] = 5000.0 + rng.normal(0.0, 10.0, (T, F))
    da = _make_da(raw, on_gpu=False)
    hits = pd.DataFrame({
        'f_start': [float(da.frequency[2])],
        'drift_rate': [0.0],
        'snr': [25.0],
        'channel_idx': [2],
        'gulp_channel_idx': [2],
        'beam_idx': [0],
        'gulp_size': [256],
        'n_poly': [1],
        'b0_gulp_mean': [0.0],
        'b0_gulp_std': [1.0],
        'b0_gulp_poly_c0': [0.0],
        'b0_gulp_poly_c1': [100.0],
        'b1_gulp_mean': [0.0],
        'b1_gulp_std': [10.0],
        'b1_gulp_poly_c0': [0.0],
        'b1_gulp_poly_c1': [5000.0],
    })
    hb = HitBrowser(da, hits)
    cut = hb.extract_hit(0, padding=32, space='cpu')
    assert abs(float(cut.data[:, 0, :].mean())) < 0.5
    assert abs(float(cut.data[:, 1, :].mean())) < 0.5
    assert 0.5 < float(cut.data[:, 1, :].std()) < 1.5

    # moving_average normalized hit near steeply sloped PFB edge
    slope = (1000.0 + 4000.0 * np.linspace(0.0, 1.0, 512)).astype('float32')
    ma_raw = (slope[None, None, :] + rng.normal(0.0, 5.0, (T, 1, 512))).astype('float32')
    ma_raw[:, 0, 20] += 80.0
    da_ma = _make_da(ma_raw, on_gpu=False)
    hits_ma = pd.DataFrame({
        'f_start': [float(da_ma.frequency[20])],
        'drift_rate': [0.0],
        'snr': [30.0],
        'channel_idx': [20],
        'gulp_channel_idx': [20],
        'beam_idx': [0],
        'bandpass': ['moving_average'],
    })
    hb_ma = HitBrowser(da_ma, hits_ma, config={'preprocess': {'bandpass': 'moving_average', 'bandpass_window': 64}})
    cut_ma = hb_ma.extract_hit(0, padding=32, space='cpu')
    bg = np.delete(cut_ma.data[:, 0, :], 20, axis=1)
    assert abs(float(bg.mean())) < 0.4


# --- Bug #8: dedoppler_simple no wraparound ---
def test_bug08_dedoppler_simple_no_wraparound():
    T, F = 16, 128
    arr = np.zeros((T, 1, F), dtype='float32')
    arr[:, 0, 1] = 10.0
    for gpu in (False, True):
        da = _make_da(arr.copy(), df=1.0, dt=1.0, on_gpu=gpu)
        out = dedoppler_simple(da, -0.5 * u.Hz / u.s)
        res = cp.asnumpy(out.data) if gpu else out.data
        assert np.all(res[:, 0, F - 16:] == 0.0)


# --- Bug #9: DDSK baseline offset ---
def test_bug09_ddsk_baseline_offset():
    F = 2048
    x = _chi2_noise(T=16, F=F, mean=100.0, seed=11)
    x[:, 0, 1000] += 250.0  # steady narrowband tone -> SK ~ 0
    da = _make_da(x)
    cfg = {
        'preprocess': {
            'flagging': {'enabled': False},
            'normalize': {
                'enabled': True,
                'bandpass': {'enabled': True, 'method': 'moving_average', 'moving_average': {'window_size': 128}},
            },
        },
        'dedoppler': {'kernel': 'ddsk', 'max_dd': 0.5, 'apply_smearing_corr': False, 'plan': 'optimal'},
        'hitsearch': {
            'threshold': 15.0,
            'boxcar_search': {'enabled': True, 'n_trials': 3},
            'iterative_blanking': {'enabled': False},
        },
    }
    pipe = GulpPipeline(da, cfg)
    hits = pipe.run()
    assert len(hits) >= 1
    assert hits.iloc[0]['ddsk'] < 0.3
    assert hits.iloc[0]['hit_sk'] < 0.3
    # Check noise background SK in pipe.dedopp_sk is near 1.0
    sk_bg = cp.asnumpy(pipe.dedopp_sk.data)
    mid_idx = sk_bg.shape[0] // 2
    bg_vals = sk_bg[mid_idx, 0, 200:800]
    assert 0.7 < float(np.nanmedian(bg_vals)) < 1.3


# --- Bug #10: merge_hits uses physical drift on stepped plan ---
def test_bug10_merge_hits_physical_drift_stepped():
    T, F = 16, 1024
    rng = np.random.default_rng(12)
    x = rng.normal(0.0, 1.0, (T, 1, F)).astype('float32')
    # Signal 1: zero drift at ch 500; Signal 2: strong fast drift (+8 ch over 16s = +0.5 Hz/s) starting at ch 502
    for t in range(T):
        x[t, 0, 500] += 10.0
        x[t, 0, 502 + (8 * t + T // 2) // T] += 10.0
    da = _make_da(x, df=1.0, dt=1.0)
    cfg = {
        'preprocess': {'normalize': {'enabled': False}},
        'dedoppler': {'kernel': 'dedoppler', 'max_dd': 1.0, 'plan': 'stepped', 'apply_smearing_corr': False},
        'hitsearch': {
            'threshold': 15.0,
            'min_fdistance': 1,
            'boxcar_search': {'enabled': False},
            'iterative_blanking': {'enabled': False},
            'merge_duplicates': True,
        },
    }
    hits = GulpPipeline(da, cfg).run()
    assert len(hits) == 2
    assert np.isclose(sorted(hits['drift_rate'].tolist()), [0.0, 0.5], atol=0.1).all()


# --- Bug #11: PeakFinderMan greedy NMS chain ---
def test_bug11_peak_finder_greedy_nms_chain():
    vals = cp.asarray([15.0, 25.0, 40.0], dtype=cp.float32)
    f = cp.asarray([10, 18, 26], dtype=cp.int32)
    t = cp.asarray([0, 1, 2], dtype=cp.int32)
    v_out, f_out, _ = filter_adjacent_hits(vals, f, t, min_spacing=10.0)
    assert cp.asnumpy(f_out).tolist() == [10, 26]
    assert cp.asnumpy(v_out).tolist() == [15.0, 40.0]


# --- Bug #12: blank_mask propagated into ddsk kernel on blanking iter >= 2 ---
def test_bug12_blank_hits_blank_mask_updates_ddsk_and_n_valid():
    T, F = 16, 1024
    x = _chi2_noise(T=T, F=F, mean=100.0, seed=13)
    # Bright crossing signal at 0 drift on ch 512; weaker signal drifting +1 ch/step crossing ch 512 at t=8
    for t in range(T):
        x[t, 0, 512] += 1000.0
        x[t, 0, 504 + t] += 150.0
    da = _make_da(x, df=1.0, dt=1.0)
    cfg = {
        'preprocess': {
            'flagging': {'enabled': False},
            'normalize': {
                'enabled': True,
                'method': 'std',
                'bandpass': {'enabled': True, 'method': 'moving_average', 'moving_average': {'window_size': 128}},
            },
        },
        'dedoppler': {'kernel': 'ddsk', 'max_dd': 1.5, 'plan': 'optimal', 'apply_smearing_corr': False},
        'hitsearch': {
            'threshold': 10.0,
            'min_fdistance': 16,
            'iterative_blanking': {'enabled': True, 'max_iter': 2, 'padding': 2},
        },
    }
    hits = GulpPipeline(da, cfg).run()
    assert len(hits) >= 2
    iter2 = hits[hits['blank_count'] == 2]
    assert len(iter2) >= 1
    assert float(iter2.iloc[0]['ddsk']) < 0.5
    assert abs(float(iter2.iloc[0]['ddsk']) - float(iter2.iloc[0]['hit_sk'])) < 0.25


# --- Bug #13: normalize +-Inf handling ---
def test_bug13_normalize_inf_handling():
    x = _chi2_noise(T=16, F=1024, mean=100.0, seed=14)
    x[3, 0, 500] = np.inf
    x[7, 0, 501] = -np.inf
    for gpu in (False, True):
        da = normalize(_make_da(x.copy(), on_gpu=gpu))
        arr = cp.asnumpy(da.data) if gpu else da.data
        assert np.all(np.isfinite(arr))
        clean = np.delete(arr, [500, 501], axis=2)
        assert 0.9 < float(np.std(clean)) < 1.1
        assert da.attrs['preprocess']['flagged_fraction'] > 0


# --- Bug #14: hit_features power accounts for boxcar_size & path scale ---
def test_bug14_hit_features_power_boxcar_and_path_scale():
    x = _chi2_noise(T=16, F=1024, mean=100.0, seed=15)
    da = normalize(_make_da(x))
    hits = pd.DataFrame({
        'gulp_channel_idx': [200, 200],
        'beam_idx': [0, 0],
        'drift_rate': [0.0, 0.0],
        'snr': [32.0, 32.0],
        'boxcar_size': [1, 16],
    })
    out = hit_features(hits, da)
    assert np.isclose(out['power'].iloc[0] / out['power'].iloc[1], 4.0, rtol=1e-5)


# --- Bug #15: sigproc & from_fil I/O robustness ---
def test_bug15_sigproc_and_filterbank_io_robustness(tmp_path):
    def _kw(name, val=None, kind=None):
        b = name.encode('ascii')
        out = struct.pack('<I', len(b)) + b
        if kind == '<l':
            out += struct.pack('<l', val)
        elif kind == '<d':
            out += struct.pack('<d', val)
        elif kind == 'str':
            vb = val.encode('ascii')
            out += struct.pack('<I', len(vb)) + vb
        return out

    # Minimal .fil with nfpc, no source_name/src_raj/src_dej
    hdr = (
        _kw('HEADER_START')
        + _kw('nbits', 32, '<l')
        + _kw('nchans', 64, '<l')
        + _kw('nifs', 1, '<l')
        + _kw('nfpc', 64, '<l')
        + _kw('tstart', 60000.0, '<d')
        + _kw('tsamp', 1.0, '<d')
        + _kw('fch1', 1000.0, '<d')
        + _kw('foff', -0.001, '<d')
        + _kw('HEADER_END')
    )
    fil_path = tmp_path / "minimal_nfpc.fil"
    fil_path.write_bytes(hdr + np.zeros((4, 64), dtype='float32').tobytes())
    assert sigproc.is_filterbank(str(fil_path))
    da = from_fil(str(fil_path))
    assert da.attrs['nfpc'] == 64
    assert da.attrs['source'] == 'UNKNOWN'

    # HEADER_END straddling byte 4096 boundary
    straddle_path = tmp_path / "straddle.fil"
    pad_len = 4096 - 4 - len(b'HEADER_START') - len(b'HEADER_')
    blob = struct.pack('<I', len(b'HEADER_START')) + b'HEADER_START' + (b'\x00' * pad_len) + b'HEADER_END'
    straddle_path.write_bytes(blob)
    assert sigproc.len_header(str(straddle_path)) == len(blob)

    # Missing HEADER_END raises ValueError instead of infinite loop
    no_eoh = tmp_path / "no_eoh.fil"
    no_eoh.write_bytes(b'not a filterbank')
    with pytest.raises(ValueError, match="HEADER_END"):
        sigproc.len_header(str(no_eoh))

    # Garbage binary bytes cleanly return is_filterbank == False
    bad_fil = tmp_path / "garbage.bin"
    bad_fil.write_bytes(b'\x05\x00\x00\x00\xff\xfe\xfd\xfc\xfb')
    assert sigproc.is_filterbank(str(bad_fil)) is False

    # to_sigproc_angle preserves minus sign on -00d...
    ang = Angle('-00d15m30.5s')
    decoded = struct.unpack('<d', sigproc.to_sigproc_angle(ang))[0]
    assert np.isclose(decoded, -1530.5, atol=1e-6)


# --- Bug #16: cadence OFF-first, HDBSCAN multi-beam, negative max_dd, tsdat format ---
def test_bug16_cadence_and_tsdat_and_negative_max_dd(tmp_path):
    # Negative max_dd without min_dd rejected cleanly
    da = _make_da(np.zeros((8, 1, 64), dtype='float32'))
    with pytest.raises(ValueError, match="non-negative"):
        dedoppler(da, max_dd=-4.0, min_dd=None)

    # tsdat writes integer channel_idx with :d
    dat_path = tmp_path / "out.dat"
    with open(dat_path, 'w') as fh:
        write_tophit_line(fh, 1, 12345, 1000.0, 0.25, 25.0)
    assert "\t12345\t" in dat_path.read_text()

    # SeticoreEventSearch on OFF-first BABACA cadence
    def _scan(is_on, idx, rows):
        return Scan(
            hits=pd.DataFrame(rows),
            tstart=60000.0 + idx * 0.01,
            tsamp=1.0,
            n_time=10,
            fch1=1000.0,
            foff=-1e-6,
            n_chan=10000,
            is_on=is_on,
            filename=f"s{idx}.h5",
        )

    t_gap = 0.01 * 86400.0
    dr = 1.0  # 1 Hz/s -> 0.000864 MHz per scan
    f_ev = 999.995
    scans_off_first = [
        _scan(False, 0, {'f_start': [999.999], 'drift_rate': [0.5], 'snr': [30.0]}),
        _scan(True, 1, {'f_start': [f_ev + dr * (1 * t_gap) / 1e6], 'drift_rate': [dr], 'snr': [40.0]}),
        _scan(False, 2, []),
        _scan(True, 3, {'f_start': [f_ev + dr * (3 * t_gap) / 1e6], 'drift_rate': [dr], 'snr': [42.0]}),
    ]
    ev_seti = SeticoreEventSearch().find_events(scans_off_first)
    assert len(ev_seti) == 2 and sorted(ev_seti['scan_idx'].tolist()) == [1, 3]

    # HDBSCANEventSearch isolates beam_idx so beam 0 OFF veto never kills beam 1 ON-only event
    scans_mb = []
    for idx, is_on in enumerate([True, False, True, False, True, False]):
        rows = []
        # Beam 0 has bright RFI in ALL ON & OFF scans at f=999.998
        rows.append({'f_start': 999.998, 'drift_rate': 0.5, 'snr': 50.0, 'beam_idx': 0})
        if is_on:
            # Beam 1 has genuine drifting ON-only signal at the SAME frequency f=999.998
            rows.append({'f_start': 999.998 + 0.5 * (idx * t_gap) / 1e6, 'drift_rate': 0.5, 'snr': 45.0, 'beam_idx': 1})
        scans_mb.append(_scan(is_on, idx, rows))

    labeled = HDBSCANEventSearch(min_on_scans=3, comb_min_size=5).label_hits(scans_mb)
    b1_events = labeled[(labeled['beam_idx'] == 1) & labeled['is_event']]
    b0_events = labeled[(labeled['beam_idx'] == 0) & labeled['is_event']]
    assert len(b1_events) == 3
    assert len(b0_events) == 0
