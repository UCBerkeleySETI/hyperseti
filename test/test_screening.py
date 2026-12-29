"""CPU tests for hyperseti.processing.screening."""
import numpy as np
import pandas as pd

from hyperseti.processing.screening import SCREEN_FLAGS, screen_hits


def test_screen_hits_nan_handling():
    rules = {
        'name': 'nan_test',
        'defaults': {'blk_sk_limit': 2.0, 'hit_sk_limit': 15.0, 'max_flag_frac': 0.5},
    }
    hits = pd.DataFrame({
        'f_start': [1000.0, 1001.0, 1002.0, 1003.0],
        'drift_rate': [0.3, 0.3, 0.3, 0.3],
        'blk_sk': [np.nan, 1.0, 1.0, 1.0],
        'hit_sk': [1.0, np.nan, 1.0, 1.0],
        'flag_frac': [0.0, 0.0, np.nan, 0.0],
    })

    strict = screen_hits(hits, rules)
    assert strict['screen_flags'].tolist() == [
        SCREEN_FLAGS['blk_sk'],
        SCREEN_FLAGS['hit_sk'],
        SCREEN_FLAGS['flag_frac'],
        0,
    ]
    assert strict['screen_pass'].tolist() == [False, False, False, True]

    permissive = screen_hits(hits, rules, reject_nan=False)
    assert permissive['screen_flags'].tolist() == [0, 0, 0, 0]
    assert permissive['screen_pass'].all()


def test_screen_hits_single_sided_zero_drift():
    rules_hi = {
        'name': 'only_hi',
        'defaults': {'zero_drift_high': 0.1},
    }
    hits = pd.DataFrame({
        'f_start': [1000.0] * 4,
        'drift_rate': [-0.05, 0.0, 0.05, 0.1],
        'in_bb_segment': [True] * 4,
    })
    out_hi = screen_hits(hits, rules_hi)
    assert out_hi['screen_flags'].tolist() == [
        0,
        SCREEN_FLAGS['zero_drift_bb'],
        SCREEN_FLAGS['zero_drift_bb'],
        0,
    ]

    rules_lo = {
        'name': 'only_lo',
        'defaults': {'zero_drift_low': -0.1},
    }
    hits_lo = pd.DataFrame({
        'f_start': [1000.0] * 4,
        'drift_rate': [-0.1, -0.05, 0.0, 0.05],
        'in_bb_segment': [True] * 4,
    })
    out_lo = screen_hits(hits_lo, rules_lo)
    assert out_lo['screen_flags'].tolist() == [
        0,
        SCREEN_FLAGS['zero_drift_bb'],
        SCREEN_FLAGS['zero_drift_bb'],
        0,
    ]


def test_screen_hits_telescope_id_nan_and_strings():
    hits = pd.DataFrame({
        'f_start': [2250.0] * 5,
        'drift_rate': [0.3] * 5,
        'snr': [20.0] * 5,
        'telescope_id': [np.nan, None, 'GBT', 6, 'Parkes'],
    })
    out = screen_hits(hits, 'gbt_seticore2')
    assert out['screen_pass'].tolist() == [True, True, False, False, True]
    assert out['screen_flags'].tolist() == [
        0,
        0,
        SCREEN_FLAGS['region_reject'],
        SCREEN_FLAGS['region_reject'],
        0,
    ]

    # Float column containing integers and NaN (pandas casts int + NaN to float64)
    hits_float = pd.DataFrame({
        'f_start': [2250.0, 2250.0],
        'drift_rate': [0.3, 0.3],
        'telescope_id': [6.0, np.nan],
    })
    out_f = screen_hits(hits_float, 'gbt_seticore2')
    assert out_f['screen_pass'].tolist() == [False, True]


def test_screen_hits_zero_drift_tol_none_guard():
    rules = {
        'name': 'tol_none',
        'defaults': {'drop_zero_drift': True, 'zero_drift_tol': None},
    }
    hits = pd.DataFrame({
        'f_start': [1000.0, 1000.0],
        'drift_rate': [0.0, 0.2],
    })
    out = screen_hits(hits, rules)
    assert out['screen_flags'].tolist() == [SCREEN_FLAGS['zero_drift'], 0]
    assert out['screen_pass'].tolist() == [False, True]


def test_screen_hits_vectorized_large_table():
    n = 10000
    rng = np.random.default_rng(7)
    f_start = np.where(np.arange(n) % 4 == 0, 2250.0, 5000.0)
    drift_rate = rng.choice([-0.5, 0.0, 0.5], size=n)
    blk_sk = np.where(np.arange(n) % 5 == 0, 2.5, 1.0)
    in_bb = (np.arange(n) % 3 == 0)
    hits = pd.DataFrame({
        'f_start': f_start,
        'drift_rate': drift_rate,
        'blk_sk': blk_sk,
        'hit_sk': np.ones(n),
        'in_bb_segment': in_bb,
        'telescope_id': np.full(n, 6, dtype='int64'),
    })
    out = screen_hits(hits, 'gbt_seticore2')
    assert out['screen_pass'].dtype == np.dtype('bool')
    assert out['screen_flags'].dtype == np.dtype('int32')
    expected_reject = (f_start == 2250.0)
    expected_blk = (blk_sk >= 2.0)
    expected_zd = in_bb & (drift_rate == 0.0)
    expected_pass = ~(expected_reject | expected_blk | expected_zd)
    assert np.array_equal(out['screen_pass'].to_numpy(), expected_pass)


def _hits(**cols):
    base = {'f_start': [1450.0, 1451.0], 'drift_rate': [0.0, 1.0], 'snr': [20.0, 30.0]}
    return pd.DataFrame({**base, **cols})


def test_bundled_rules_not_shadowed_by_directory(tmp_path, monkeypatch):
    from hyperseti.processing.screening import load_rules

    (tmp_path / 'multibeam').mkdir()
    monkeypatch.chdir(tmp_path)
    assert load_rules('multibeam')['name'] == 'multibeam'


def test_load_rules_rejects_malformed_rule_sets(tmp_path):
    import pytest
    from hyperseti.processing.screening import load_rules

    empty = tmp_path / 'empty.yaml'
    empty.write_text('# nothing here\n')
    for rules in (str(empty), {'regions': [{'name': 'a', 'f_hi': 3}]}, {'telescope': 'GBTT'},
                  {'multibeam': {'min_beams': 1}}):
        with pytest.raises(ValueError):
            load_rules(rules)


def test_missing_broadband_flag_is_not_broadband():
    rules = {'defaults': {'zero_drift_low': -0.1, 'zero_drift_high': 0.1}}
    combined = pd.concat([_hits(in_bb_segment=[True, True]), _hits()], ignore_index=True)
    flags = screen_hits(combined, rules)['screen_flags'].tolist()
    assert flags == [SCREEN_FLAGS['zero_drift_bb'], 0, 0, 0]


def test_ignored_rules_are_logged():
    from logbook import TestHandler

    with TestHandler() as log:
        screen_hits(_hits(), {'defaults': {'max_flag_frac': 0.1}})
        screen_hits(_hits(), {'default': {'hit_sk_limit': 3.0}})
    text = '\n'.join(log.formatted_records)
    assert 'no flag_frac column' in text
    assert "unknown key(s) ['default']" in text


def test_screening_pathlike_negative_beams_and_warnings(tmp_path):
    from pathlib import Path
    import logbook
    from hyperseti.observation.telescopes import extract_tel_ids
    from hyperseti.processing.screening import load_rules, multibeam_coincidence

    yml = tmp_path / 'rules.yaml'
    yml.write_text("name: custom\ndefaults:\n  hit_sk_limit: 10.0\n  bogus_key: 1\n")
    rules = load_rules(Path(yml))
    assert rules['name'] == 'custom'

    df_tel = pd.DataFrame({'telescope_id': [None, np.nan, 'GBT', 'Parkes']})
    _, valid, first_tid = extract_tel_ids(df_tel, None, len(df_tel))
    assert first_tid == 6
    assert bool(valid[2]) and not bool(valid[0])

    df_mb = pd.DataFrame({
        'f_start': [1420.0, 1420.0, np.nan],
        'drift_rate': [0.1, 0.1, 0.1],
        'snr': [30.0, 15.0, 20.0],
        'beam_idx': [-1, 0, 1],
    })
    n_beams, contrast = multibeam_coincidence(df_mb, freq_tol_hz=100.0, drift_tol=0.1)
    assert list(n_beams) == [2, 2, 1]
    assert np.isclose(contrast[0], 2.0)
    assert np.isclose(contrast[1], 0.5)
    assert np.isinf(contrast[2])

    df_hits = pd.DataFrame({'f_start': [1420.0], 'drift_rate': [0.5], 'snr': [25.0], 'hit_sk': [1.0]})
    with logbook.TestHandler() as handler:
        screen_hits(df_hits, rules)
        assert any('bogus_key' in rec.message for rec in handler.records)


def test_screen_hits_empty_dataframe():
    from hyperseti.processing.hitsearch import create_empty_hits_table

    empty = create_empty_hits_table()
    out = screen_hits(empty, "gbt_seticore2", telescope="GBT")
    assert len(out) == 0
    assert "screen_pass" in out.columns and "screen_flags" in out.columns


def _hits_for_screen():
    return pd.DataFrame({'f_start': [800.0, 2250.0, 5000.0, 5000.0, 8200.0, 8200.0],
                         'drift_rate': [0.5, 0.5, 0.5, 0.0, 0.05, 0.5],
                         'snr': [20.0] * 6,
                         'hit_sk': [5.0, 1.0, 20.0, 1.0, 1.0, 1.0],
                         'blk_sk': [1.0, 1.0, 1.0, 1.0, 1.0, 3.0],
                         'in_bb_segment': [False, False, False, True, False, False]})


def test_screen_gbt_rules():
    h = screen_hits(_hits_for_screen(), 'gbt_seticore2', telescope='GBT')
    f = h['screen_flags'].tolist()
    assert f[0] == SCREEN_FLAGS['hit_sk']
    assert f[1] == SCREEN_FLAGS['region_reject']
    assert f[2] == SCREEN_FLAGS['hit_sk']
    assert f[3] == SCREEN_FLAGS['zero_drift_bb']
    assert f[4] == SCREEN_FLAGS['zero_drift_bb']
    assert f[5] == SCREEN_FLAGS['blk_sk']
    assert h['screen_pass'].tolist() == [False] * 6


def test_screen_rules_check_telescope():
    h = screen_hits(_hits_for_screen(), 'gbt_seticore2', telescope='Parkes')
    assert h['screen_pass'].all()
    h = _hits_for_screen()
    h['telescope_id'] = 6
    assert not screen_hits(h, 'gbt_seticore2')['screen_pass'].any()


def test_screen_custom_rules_and_drop():
    from hyperseti.processing.screening import load_rules

    rules = {'name': 'custom', 'defaults': {'drop_zero_drift': True, 'max_flag_frac': 0.5},
             'regions': [{'name': 'r', 'f_lo': 0, 'f_hi': 1000, 'reject': True, 'telescope': 'ATA'}]}
    h = pd.DataFrame({'f_start': [500.0, 500.0, 1500.0], 'drift_rate': [0.1, 0.0, 0.1],
                      'snr': [20.0] * 3, 'flag_frac': [0.0, 0.0, 0.9]})
    out = screen_hits(h, rules, telescope='GBT')
    assert out['screen_flags'].tolist() == [0, SCREEN_FLAGS['zero_drift'], SCREEN_FLAGS['flag_frac']]
    assert len(screen_hits(h, rules, telescope='ATA', drop=True)) == 0
    assert load_rules('gbt_seticore2')['telescope'] == 'GBT'
