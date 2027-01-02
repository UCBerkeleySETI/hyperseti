""" Tests for hyperseti.io.stamps (CPU only) """
import h5py
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from hyperseti.core.data_array import from_metadata
from hyperseti.io import write_stamps, read_stamps, load_data

N_T, N_B, N_F = 8, 3, 256
DT, DF, F0 = 2.0, -500.0, 2000.0          # s, Hz (descending band), MHz
T0 = Time(60123.25, format='mjd')


def _array(x):
    md = {'frequency_start': F0 * u.MHz, 'frequency_step': DF * u.Hz, 'time_start': T0,
          'time_step': DT * u.s, 'dims': ('time', 'beam_id', 'frequency')}
    d = from_metadata(x, md)
    d.attrs.update({'name': 'obs.h5', 'source': 'SRC', 'telescope_id': 64,
                    'sky_coord': SkyCoord(10 * u.deg, -45 * u.deg)})
    return d


def _data():
    rng = np.random.default_rng(3)
    return rng.normal(100, 1, (N_T, N_B, N_F)).astype('float32')


def _hits():
    step = DF / 1e6
    rows = []
    for chan, shift, ex_l, ex_u, beam in [(120, 7, -1, 2, 1), (3, -5, -2, 0, 0), (250, 6, 0, 3, 2)]:
        f = F0 + chan * step
        rows.append({'f_start': f, 'f_end': f + shift * step, 'drift_rate': shift * DF / ((N_T - 1) * DT),
                     'snr': 25.0, 'channel_idx': chan, 'gulp_channel_idx': chan, 'beam_idx': beam,
                     'extent_lower': ex_l, 'extent_upper': ex_u, 'source': 'SRC', 'flagged': False})
    return pd.DataFrame(rows)


def test_stamps_roundtrip(tmp_path):
    x = _data()
    hits = _hits()
    fn = str(tmp_path / 'obs.stamps.h5')
    write_stamps(hits, _array(x), fn, padding=4)
    stamps = read_stamps(fn)
    assert len(stamps) == 3

    # Hit 0: drift path [120, 127] + extent [-1, +2] + padding 4 -> channels 115..133
    d, hit = stamps[0]
    assert d.shape == (N_T, N_B, 19) and d.dims == ('time', 'beam_id', 'frequency')
    assert np.array_equal(d.data, x[:, :, 115:134])
    assert np.isclose(d.frequency.start.to('MHz').value, F0 + 115 * DF / 1e6)
    assert np.isclose(d.frequency.step.to('Hz').value, DF)
    assert np.isclose(d.time.time_start.mjd, T0.mjd) and np.isclose(d.time.step.to('s').value, DT)
    assert d.attrs['telescope_id'] == 64 and np.isclose(d.attrs['sky_coord'].dec.deg, -45)
    assert hit['channel_idx'] == 120 and hit['source'] == 'SRC' and hit['flagged'] == False
    pd.testing.assert_series_equal(hit, hits.iloc[0], check_names=False)

    # Hit 1: near the lower band edge, 3 + (-5) - 2 - 4 = -8 -> clipped at channel 0
    d, _ = stamps[1]
    assert d.attrs['chan_start'] == 0 and d.shape[2] == 3 + 0 + 4 + 1
    assert np.array_equal(d.data, x[:, :, 0:8])
    with h5py.File(fn, 'r') as h5:
        a = h5['stamps/000001'].attrs
        assert a['n_clip_lower'] == 8 and a['n_clip_upper'] == 0
        a = h5['stamps/000002'].attrs
        assert a['n_clip_lower'] == 0 and a['n_clip_upper'] == (250 + 6 + 3 + 4 + 1) - N_F
        assert h5['stamps/000000'].compression == 'gzip'
        assert h5.attrs['format'] == 'hyperseti-stamps' and h5.attrs['n_stamps'] == 3
    # Hit 2: near the upper band edge
    d, _ = stamps[2]
    assert np.array_equal(d.data, x[:, :, 246:N_F])

    # Selected rows only
    sel = read_stamps(fn, hit_rows=[2])
    assert len(sel) == 1 and sel[0][1]['channel_idx'] == 250


def test_stamps_single_beam_and_normalized(tmp_path):
    x = _data()
    hits = _hits()
    # Gulp statistics for beam 1 (as the pipeline stores them): used for hit 0
    hits['b1_gulp_mean'] = [99.0, np.nan, np.nan]
    hits['b1_gulp_std'] = [2.0, np.nan, np.nan]
    fn = str(tmp_path / 'norm.stamps.h5')
    write_stamps(hits, _array(x), fn, padding=2, normalized=True, all_beams=False)
    stamps = read_stamps(fn)
    d, _ = stamps[0]
    assert d.shape[1] == 1 and int(np.asarray(d.beam_id)[0]) == 1
    assert d.attrs['normalization'] == 'gulp'
    assert np.allclose(d.data[:, 0], (x[:, 1, 117:132] - 99.0) / 2.0)
    d, _ = stamps[2]                 # no gulp columns: per-stamp median / MAD
    assert d.attrs['normalization'] == 'stamp'
    assert abs(np.median(d.data)) < 1e-6


def test_stamps_from_file(tmp_path):
    """ write_stamps accepts a filename (h5py-backed DataArray) """
    x = _data()
    h5_path = tmp_path / 'obs.h5'
    with h5py.File(h5_path, 'w') as h5:
        ds = h5.create_dataset('data', data=x)
        for k, v in dict(source_name='SRC', tstart=T0.mjd, tsamp=DT, fch1=F0, foff=DF / 1e6).items():
            ds.attrs[k] = v
    fn = str(tmp_path / 'f.stamps.h5')
    write_stamps(_hits(), str(h5_path), fn, padding=0, compression='lzf')
    d, hit = read_stamps(fn)[0]
    assert np.array_equal(d.data, x[:, :, 119:130])
    assert 'sky_coord' not in d.attrs
    with pytest.raises(ValueError, match='not a hyperseti stamps'):
        read_stamps(str(h5_path))


def test_write_hit_table_handles_nullable_boolean(tmp_path):
    from hyperseti.io.stamps import _write_hit_table

    df = pd.DataFrame({
        'snr': [15.0, 20.0],
        'screen_pass': pd.Series([True, pd.NA], dtype='boolean'),
        'flag_ok': pd.Series([True, False], dtype='boolean'),
    })
    with h5py.File(tmp_path / 'stamps.h5', 'w') as h5:
        _write_hit_table(h5.create_group('hits'), df)
        assert np.isnan(h5['hits']['screen_pass'][1])
        assert h5['hits']['flag_ok'].dtype == np.bool_
