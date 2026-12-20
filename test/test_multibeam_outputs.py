""" Tests for .dat frequency columns, incoherentPower in .hits files, and multibeam screening

CPU only: synthetic numpy-backed DataArrays.
"""
import h5py
import logbook
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from hyperseti.data_array import from_metadata
from hyperseti.dedoppler import drift_offsets
from hyperseti.barycentric import barycentric_velocity, barycentric_frequency
from hyperseti.io.hit_writers import (write_dat, incoherent_power, signal_frequency_range,
                                      signal_channel_range, path_shift)
from hyperseti.screening import (screen_hits, describe_flags, multibeam_coincidence, SCREEN_FLAGS,
                                 load_rules)

N_T, DT, DF = 16, 1.0, 1000.0          # time steps, s, Hz
F0 = 1400.0                            # MHz
SC = SkyCoord('19h30m00s', '+20d00m00s')


def _array(data, foff_hz=DF, sky_coord=SC, telescope_id=6):
    md = {'frequency_start': F0 * u.MHz, 'frequency_step': foff_hz * u.Hz,
          'time_start': Time('2024-03-01T12:00:00'), 'time_step': DT * u.s,
          'dims': ('time', 'beam_id', 'frequency')}
    d = from_metadata(np.asarray(data, dtype='float32'), md)
    d.attrs.update({'name': 'test.h5', 'source': 'TEST'})
    if sky_coord is not None:
        d.attrs['sky_coord'] = sky_coord
    if telescope_id is not None:
        d.attrs['telescope_id'] = telescope_id
    return d


def _hit(chan, shift, foff_hz=DF, ex_l=None, ex_u=None, beam=0, snr=20.0, **kw):
    f_start = F0 + chan * foff_hz / 1e6
    row = {'f_start': f_start, 'f_end': f_start + shift * foff_hz / 1e6,
           'drift_rate': shift * foff_hz / ((N_T - 1) * DT), 'snr': snr,
           'channel_idx': chan, 'gulp_channel_idx': chan, 'beam_idx': beam}
    if ex_l is not None:
        row.update({'extent_lower': ex_l, 'extent_upper': ex_u})
    row.update(kw)
    return row


def _read_dat_rows(fn):
    lines = open(fn).read().splitlines()
    header = [c.strip() for c in lines[7][1:].split('\t') if c.strip()]
    rows = [l.split('\t') for l in lines if not l.startswith('#')]
    return header, pd.DataFrame(rows, columns=header).apply(pd.to_numeric)


# --- .dat freq_start / freq_end / Corrected_Frequency -------------------------------
@pytest.mark.parametrize('foff_hz', [DF, -DF])
def test_signal_frequency_range(foff_hz):
    hits = pd.DataFrame([_hit(100, 5, foff_hz, -2, 3), _hit(200, -4, foff_hz, 0, 1), _hit(300, 0, foff_hz, -1, 0)])
    assert path_shift(hits, N_T, DT, foff_hz / 1e6).tolist() == [5, -4, 0]
    lo, hi = signal_channel_range(hits, N_T, DT, foff_hz / 1e6)
    assert lo.tolist() == [-2, -4, -1] and hi.tolist() == [8, 1, 0]
    f_lo, f_hi = signal_frequency_range(hits, N_T, DT, foff_hz / 1e6)
    fs = hits['f_start'].to_numpy()
    step = foff_hz / 1e6
    exp_a, exp_b = fs + lo * step, fs + hi * step
    assert np.allclose(f_lo, np.minimum(exp_a, exp_b)) and np.allclose(f_hi, np.maximum(exp_a, exp_b))
    # Without f_end or extents: path from drift_rate only
    h2 = hits.drop(columns=['f_end', 'extent_lower', 'extent_upper'])
    lo2, hi2 = signal_channel_range(h2, N_T, DT, foff_hz / 1e6)
    assert lo2.tolist() == [0, -4, 0] and hi2.tolist() == [5, 0, 0]


def test_write_dat_frequency_columns(tmp_path):
    d = _array(np.zeros((N_T, 1, 512)))
    hits = pd.DataFrame([_hit(100, 5, ex_l=-2, ex_u=3), _hit(400, -4, ex_l=0, ex_u=1)])
    fn = str(tmp_path / 'out.dat')
    write_dat(hits, fn, d)
    header, rows = _read_dat_rows(fn)
    assert len(header) == 12 and rows.shape[1] == 12
    assert np.allclose(rows['Uncorrected_Frequency'], hits['f_start'], atol=1e-6)
    step = DF / 1e6
    assert np.allclose(rows['freq_start'], [F0 + 98 * step, F0 + 396 * step], atol=1e-6)
    assert np.allclose(rows['freq_end'], [F0 + 108 * step, F0 + 401 * step], atol=1e-6)
    # Barycentric: independent of write_dat's own call path
    v = barycentric_velocity(d)
    f_bary = barycentric_frequency(hits['f_start'].to_numpy(), v)
    assert np.allclose(rows['Corrected_Frequency'], f_bary, atol=1.5e-6)
    assert not np.allclose(rows['Corrected_Frequency'], rows['Uncorrected_Frequency'], atol=1e-3)
    # Opting out
    write_dat(hits, fn, d, barycentric=False)
    _, rows = _read_dat_rows(fn)
    assert np.array_equal(rows['Corrected_Frequency'], rows['Uncorrected_Frequency'])


@pytest.mark.parametrize('sky_coord, tel', [(None, 6), (SC, None), (SC, 0)])
def test_write_dat_uncorrected_with_one_warning(tmp_path, sky_coord, tel):
    d = _array(np.zeros((N_T, 1, 512)), sky_coord=sky_coord, telescope_id=tel)
    hits = pd.DataFrame([_hit(100, 5), _hit(200, 3), _hit(300, -1)])
    fn = str(tmp_path / 'out.dat')
    with logbook.TestHandler(level=logbook.WARNING) as handler:
        write_dat(hits, fn, d)
    warns = [r for r in handler.records if 'Corrected_Frequency' in r.message]
    assert len(warns) == 1
    _, rows = _read_dat_rows(fn)
    assert np.array_equal(rows['Corrected_Frequency'], rows['Uncorrected_Frequency'])


def test_tsdat_reuses_write_dat(tmp_path):
    from hyperseti.tsdat import cmd_tool
    h5_path = tmp_path / 'obs.h5'
    with h5py.File(h5_path, 'w') as h5:
        ds = h5.create_dataset('data', data=np.zeros((N_T, 1, 512), dtype='float32'))
        for k, v in dict(source_name='TEST', tstart=60370.5, tsamp=DT, fch1=F0, foff=DF / 1e6,
                         src_raj=19.5, src_dej=20.0, telescope_id=6).items():
            ds.attrs[k] = v
    hits = pd.DataFrame([_hit(100, 5, ex_l=-2, ex_u=3)])
    csv = tmp_path / 'hits.csv'
    hits.to_csv(csv, index=False)
    cmd_tool(['-M', '4', '-o', str(tmp_path), str(csv), str(h5_path)])
    header, rows = _read_dat_rows(tmp_path / 'obs.dat')
    assert len(header) == 12
    assert 'obs_length:  16.000000' in open(tmp_path / 'obs.dat').read()
    assert np.isclose(rows['freq_start'][0], F0 + 98 * DF / 1e6, atol=1e-6)
    assert np.isclose(rows['freq_end'][0], F0 + 108 * DF / 1e6, atol=1e-6)
    assert abs(rows['Corrected_Frequency'][0] - rows['Uncorrected_Frequency'][0]) > 1e-3
    # Old-style CSV with only the four required columns still works
    hits[['drift_rate', 'f_start', 'snr', 'channel_idx']].to_csv(csv, index=False)
    cmd_tool(['-M', '4', '-l', '16', '--no-barycentric', '-o', str(tmp_path), str(csv), str(h5_path)])
    _, rows = _read_dat_rows(tmp_path / 'obs.dat')
    assert rows['Corrected_Frequency'][0] == rows['Uncorrected_Frequency'][0]
    assert np.isclose(rows['freq_end'][0] - rows['freq_start'][0], 5 * DF / 1e6, atol=1e-6)


# --- incoherentPower ---------------------------------------------------------------
def _inject(x, chan, shift, amps, width=1):
    t = np.arange(N_T)
    path = chan + drift_offsets(shift, t, N_T)
    for b, a in enumerate(amps):
        for k in range(width):
            x[t, b, path + k - width // 2] += a
    return x


@pytest.mark.parametrize('width', [1, 3])
def test_incoherent_power(width):
    rng = np.random.default_rng(1)
    levels = np.array([100.0, 200.0, 50.0])
    x = levels[None, :, None] + rng.normal(0, 0.01, (N_T, 3, 512))
    x = _inject(x, 200, 9, amps=[10.0, 5.0, 0.0], width=width)
    hits = pd.DataFrame([_hit(200, 9, ex_l=-(width // 2), ex_u=width // 2, boxcar_size=width)])
    p = incoherent_power(hits, _array(x))
    expected = (10.0 + 5.0) * width / np.sqrt(width)
    assert np.isclose(p[0], expected, rtol=1e-2)


def test_incoherent_power_band_edge():
    x = np.full((N_T, 2, 128), 10.0)
    x = _inject(x, 2, 0, amps=[4.0, 4.0])
    hits = pd.DataFrame([_hit(2, 0), _hit(127, 12)])    # second path runs off the band
    p = incoherent_power(hits, _array(x))
    assert np.isclose(p[0], 8.0) and np.isclose(p[1], 0.0)


def test_hits_capnp_incoherent_power(tmp_path):
    pytest.importorskip('capnp')
    from hyperseti.io.hit_writers import write_hits_capnp, read_hits_capnp
    x = np.full((N_T, 2, 512), 100.0)
    x = _inject(x, 200, 6, amps=[8.0, 2.0])
    hits = pd.DataFrame([_hit(200, 6, power=8.0)])
    fn = str(tmp_path / 'mb.hits')
    write_hits_capnp(hits, fn, _array(x), stamp_margin=10)
    s = read_hits_capnp(fn)[0]['signal']
    assert np.isclose(s['power'], 8.0) and np.isclose(s['incoherentPower'], 10.0, rtol=1e-6)
    # Single beam: incoherentPower = power
    write_hits_capnp(hits, fn, _array(x[:, :1]), stamp_margin=10)
    s = read_hits_capnp(fn)[0]['signal']
    assert s['incoherentPower'] == s['power'] == 8.0
    # A precomputed incoherent_power column takes priority
    write_hits_capnp(hits.assign(incoherent_power=3.5), fn, _array(x), stamp_margin=10)
    assert read_hits_capnp(fn)[0]['signal']['incoherentPower'] == 3.5


# --- multibeam screening -------------------------------------------------------------
def _mb_table():
    rows = []
    # A: same signal in beams 0-3 (RFI-like), small offsets within tolerance
    for b, (df_hz, dd, snr) in enumerate([(0, 0, 30), (2, 0.01, 28), (-2, -0.02, 31), (1, 0.0, 29)]):
        rows.append({'f_start': 1400.1 + df_hz / 1e6, 'drift_rate': 0.5 + dd, 'snr': snr, 'beam_idx': b})
    # B: strong in beam 0, weak copy in beam 1 (localised source between beams)
    rows += [{'f_start': 1400.2, 'drift_rate': -0.3, 'snr': 60, 'beam_idx': 0},
             {'f_start': 1400.2, 'drift_rate': -0.3, 'snr': 15, 'beam_idx': 1}]
    # C: same frequency in 3 beams, but different drift rates: not coincident
    rows += [{'f_start': 1400.3, 'drift_rate': d, 'snr': 20, 'beam_idx': b} for b, d in enumerate([0.1, 0.5, 1.0])]
    # D: single-beam hit; E: same beam twice (gulp overlap duplicate) counts once
    rows += [{'f_start': 1400.4, 'drift_rate': 0.0, 'snr': 20, 'beam_idx': 2}]
    rows += [{'f_start': 1400.5, 'drift_rate': 0.2, 'snr': 20, 'beam_idx': 1},
             {'f_start': 1400.5 + 1e-6, 'drift_rate': 0.2, 'snr': 21, 'beam_idx': 1}]
    return pd.DataFrame(rows)


def test_multibeam_coincidence():
    h = _mb_table()
    n_beams, contrast = multibeam_coincidence(h, freq_tol_hz=5.0, drift_tol=0.05)
    assert n_beams.tolist() == [4, 4, 4, 4, 2, 2, 1, 1, 1, 1, 1, 1]
    assert np.isclose(contrast[4], 4.0) and np.isclose(contrast[5], 0.25)
    assert np.isinf(contrast[6:]).all()
    assert np.isclose(contrast[2], 31 / 30)
    # Tighter frequency tolerance splits group A
    n_beams, _ = multibeam_coincidence(h, freq_tol_hz=0.5, drift_tol=0.05)
    assert n_beams[:4].tolist() == [1, 1, 1, 1]
    # Small chunks give the same answer
    assert np.array_equal(multibeam_coincidence(h, 5.0, 0.05, chunk=2)[0],
                          multibeam_coincidence(h, 5.0, 0.05)[0])


def test_multibeam_group_by():
    h = _mb_table().iloc[:4].copy()
    h['obs_id'] = ['a', 'a', 'b', 'b']
    n_beams, _ = multibeam_coincidence(h, 5.0, 0.05, group_by='obs_id')
    assert n_beams.tolist() == [2, 2, 2, 2]


def test_screen_multibeam_rules():
    h = _mb_table()
    rules = {'name': 'mb', 'multibeam': {'min_beams': 3, 'freq_tol_hz': 5.0, 'drift_tol': 0.05}}
    out = screen_hits(h, rules)
    mb = SCREEN_FLAGS['multibeam']
    assert out['screen_flags'].tolist() == [mb] * 4 + [0] * 8
    assert out['mb_n_beams'].tolist()[:6] == [4, 4, 4, 4, 2, 2]
    assert describe_flags(mb | SCREEN_FLAGS['beam_contrast']) == ['multibeam', 'beam_contrast']

    rules['multibeam']['min_snr_contrast'] = 1.5
    out = screen_hits(h, rules)
    bc = SCREEN_FLAGS['beam_contrast']
    assert out['screen_flags'].tolist() == [mb | bc] * 4 + [0, bc] + [0] * 6

    # Bundled rule set, and combined with a telescope rule set
    assert load_rules('multibeam')['multibeam']['min_beams'] == 3
    gbt_rules = {'name': 'gbt', 'telescope': 'GBT', 'regions': [{'f_lo': 1400.35, 'f_hi': 1400.45, 'reject': True}]}
    out = screen_hits(h, [gbt_rules, 'multibeam'], telescope='GBT')
    assert out['screen_flags'].tolist()[:4] == [mb] * 4
    assert out['screen_flags'].tolist()[9] == SCREEN_FLAGS['region_reject']
    assert out['screen_pass'].sum() == 7 and 'mb_n_beams' in out
    assert len(screen_hits(h, [gbt_rules, 'multibeam'], telescope='GBT', drop=True)) == 7
    # Rule sets for another telescope are not applied
    mb_pks = {'name': 'x', 'telescope': 'Parkes', 'multibeam': {'min_beams': 2}}
    assert screen_hits(h, mb_pks, telescope='GBT')['screen_pass'].all()


def test_screen_multibeam_path_snr_columns():
    """ Per-beam path S/N columns (b{k}_path_snr) give the contrast directly """
    h = pd.DataFrame({'f_start': [1400.0, 1401.0], 'drift_rate': [0.1, 0.1], 'snr': [30.0, 30.0],
                      'beam_idx': [0, 1],
                      'b0_path_snr': [30.0, 25.0], 'b1_path_snr': [5.0, 30.0], 'b2_path_snr': [4.0, 28.0]})
    _, contrast = multibeam_coincidence(h)
    assert np.allclose(contrast, [6.0, 30.0 / 28.0])
    out = screen_hits(h, {'name': 'c', 'multibeam': {'min_snr_contrast': 2.0}})
    assert out['screen_flags'].tolist() == [0, SCREEN_FLAGS['beam_contrast']]


def test_screen_multibeam_validation_and_single_beam():
    h = _mb_table()
    with pytest.raises(ValueError, match='Unknown multibeam'):
        screen_hits(h, {'name': 'bad', 'multibeam': {'min_beam': 3}})
    with pytest.raises(ValueError, match='>= 2'):
        screen_hits(h, {'name': 'bad', 'multibeam': {'min_beams': 1}})
    single = h.assign(beam_idx=0)
    out = screen_hits(single, {'name': 'mb', 'multibeam': {'min_beams': 2, 'min_snr_contrast': 1.5}})
    assert out['screen_pass'].all()
    assert len(screen_hits(h.iloc[:0], 'multibeam')) == 0
