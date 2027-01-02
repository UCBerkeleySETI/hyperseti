"""Preflag frequency ranges and flag files (preprocess.preflag.ranges / file)."""
import os

import numpy as np
import pytest
import yaml
from astropy import units as u
from astropy.time import Time

from hyperseti.config import merge_config
from hyperseti.core.data_array import from_metadata
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.processing.preprocess import bundled_flag_files, load_flag_file, preflag_ranges, range_channel_mask
from hyperseti.processing.preprocess.preflag import check_ranges

needs_gpu = pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')


def _array(n_chan=100, f0=1000.0, df_hz=1e4):
    md = {'frequency_start': f0 * u.MHz, 'time_start': Time('2025-01-01T00:00:00'),
          'time_step': 1.0 * u.s, 'frequency_step': df_hz * u.Hz, 'dims': ('time', 'beam_id', 'frequency')}
    return from_metadata(np.ones((4, 1, n_chan), dtype='float32'), md)


@pytest.mark.parametrize('df_hz', [1e4, -1e4])
def test_range_channel_mask_overlap(df_hz):
    """A channel is flagged when its interval (centre +- half a channel) overlaps the range."""
    d = _array(df_hz=df_hz)                       # 10 kHz channels from 1000 MHz, up or down
    sign = 1 if df_hz > 0 else -1
    centre = lambda i: 1000.0 + sign * i * 0.01   # noqa: E731
    # Range inside channel 10 only
    m = range_channel_mask(d, [{'f_lo': centre(10) - 0.001, 'f_hi': centre(10) + 0.001}])
    assert np.flatnonzero(m).tolist() == [10]
    # Range from the middle of channel 20 to the middle of channel 23: channels 20-23
    lo, hi = sorted((centre(20), centre(23)))
    m = range_channel_mask(d, [{'f_lo': lo, 'f_hi': hi}])
    assert np.flatnonzero(m).tolist() == [20, 21, 22, 23]
    # Outside the band, and partly outside
    assert not range_channel_mask(d, [{'f_lo': 2000.0, 'f_hi': 2001.0}]).any()
    edge = sorted((centre(-50), centre(2)))
    assert np.flatnonzero(range_channel_mask(d, [{'f_lo': edge[0], 'f_hi': edge[1]}])).tolist() == [0, 1, 2]
    assert not range_channel_mask(d, []).any()


def test_bundled_gbt_list_matches_seticore2_rules():
    """gbt_known_rfi holds exactly the reject: true regions of the gbt_seticore2 screening rules."""
    from hyperseti.processing.screening import load_rules
    assert 'gbt_known_rfi' in bundled_flag_files()
    flags = {(r['f_lo'], r['f_hi']) for r in load_flag_file('gbt_known_rfi')}
    rules = load_rules('gbt_seticore2')
    rejects = {(float(r['f_lo']), float(r['f_hi'])) for r in rules['regions'] if r.get('reject')}
    assert flags == rejects and len(flags) == 4


def test_flag_files_yaml_csv_and_lists(tmp_path):
    y = tmp_path / 'a.yaml'
    y.write_text(yaml.safe_dump({'telescope': 'GBT', 'ranges': [{'name': 'x', 'f_lo': 1.0, 'f_hi': 2.0}]}))
    bare = tmp_path / 'b.yml'
    bare.write_text(yaml.safe_dump([{'f_lo': 3, 'f_hi': 4}]))
    c = tmp_path / 'c.csv'
    c.write_text('f_lo,f_hi,name\n5,6,gnss\n7.5,8,\n')
    assert load_flag_file(y) == [{'f_lo': 1.0, 'f_hi': 2.0, 'name': 'x'}]
    assert load_flag_file(bare) == [{'f_lo': 3.0, 'f_hi': 4.0, 'name': ''}]
    assert [r['f_lo'] for r in load_flag_file(c)] == [5.0, 7.5]
    conf = {'file': [os.fspath(y), os.fspath(c)], 'ranges': [{'f_lo': 9, 'f_hi': 10}]}
    assert [r['f_lo'] for r in preflag_ranges(conf)] == [1.0, 5.0, 7.5, 9.0]
    assert preflag_ranges({'file': None, 'ranges': []}) == []
    assert len(preflag_ranges({'file': 'gbt_known_rfi'})) == 4


def test_flag_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match='gbt_known_rfi'):
        load_flag_file('no_such_list')
    for bad in ([{'f_lo': 2, 'f_hi': 1}], [{'f_lo': 1}], [{'f_lo': 1, 'f_hi': 2, 'colour': 'r'}], [5],
                [{'f_lo': 'a', 'f_hi': 2}]):
        with pytest.raises(ValueError):
            check_ranges(bad)
    c = tmp_path / 'bad.csv'
    c.write_text('f_lo,f_hi\n3,2\n')
    with pytest.raises(ValueError, match='f_lo <= f_hi'):
        load_flag_file(c)


def test_preflag_config_validation():
    cfg = merge_config({'preprocess': {'preflag': {'file': 'gbt_known_rfi',
                                                   'ranges': [{'f_lo': 1, 'f_hi': 2.5, 'name': 'x'}]}}})
    assert cfg['preprocess']['preflag']['ranges'][0]['f_hi'] == 2.5
    for bad, match in (({'ranges': [{'f_lo': 3, 'f_hi': 2}]}, 'f_lo <= f_hi'),
                       ({'ranges': [{'f_lo': 1}]}, "needs 'f_hi'"),
                       ({'ranges': [{'f_lo': 1, 'f_hi': 2, 'colour': 'r'}]}, 'Unknown key'),
                       ({'file': ['a.yaml', 3]}, r"file\[1\]")):
        with pytest.raises(ValueError, match=match):
            merge_config({'preprocess': {'preflag': bad}})


def test_flow_line_shows_preflag_ranges():
    from hyperseti.cli.check_config import flow_summary
    cfg = merge_config({'preprocess': {'preflag': {'file': 'gbt_known_rfi',
                                                   'ranges': [{'f_lo': 1, 'f_hi': 2}]}}})
    assert 'preflag(edges 32, coarse; file gbt_known_rfi; 1 range)' in flow_summary(cfg)


@needs_gpu
def test_pipeline_preflag_range_removes_signal(tmp_path):
    """A range over an injected signal removes its hit and zeroes its channels; others stay."""
    import setigen as stg
    import hyperseti
    frame = stg.Frame(fchans=2**14, tchans=16, df=2.7939677238464355 * u.Hz, dt=18.253611008 * u.s,
                      fch1=6095.214842353016 * u.MHz, seed=7)
    frame.add_noise(x_mean=10, noise_type='chi2')
    idx = (4000, 12000)
    for f_idx in idx:
        frame.add_signal(stg.constant_path(f_start=frame.get_frequency(f_idx), drift_rate=0.0 * u.Hz / u.s),
                         stg.constant_t_profile(level=frame.get_intensity(snr=50)),
                         stg.gaussian_f_profile(width=8 * u.Hz), stg.constant_bp_profile(level=1))
    f_sig = frame.get_frequency(idx[0]) / 1e6          # MHz
    csv = tmp_path / 'flags.csv'
    csv.write_text(f"f_lo,f_hi,name\n{f_sig - 1e-4},{f_sig + 1e-4},test\n")
    base = {'dedoppler': {'max_dd': 1.0}, 'hitsearch': {'threshold': 20}}
    with hyperseti.find_et(frame, base) as hb:
        assert all((np.abs(hb.hit_table['channel_idx'] - i) < 5).any() for i in idx)
    cfg = {**base, 'preprocess': {'preflag': {'file': os.fspath(csv)}}}
    with hyperseti.find_et(frame, cfg) as hb:
        hits = hb.hit_table
    assert not (np.abs(hits['channel_idx'] - idx[0]) < 5).any()
    assert (np.abs(hits['channel_idx'] - idx[1]) < 5).any()


def test_flag_csv_with_byte_order_mark(tmp_path):
    path = tmp_path / 'bands.csv'
    path.write_bytes(b'\xef\xbb\xbff_lo,f_hi,name\n1,2,a\n')
    assert load_flag_file(path) == [{'f_lo': 1.0, 'f_hi': 2.0, 'name': 'a'}]
