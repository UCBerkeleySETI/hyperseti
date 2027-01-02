"""Tests for Stage 2 component grouping, morphology classification, and RFI source ID."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hyperseti.processing.classification import (CLASSIFICATION_COLUMNS, SIGNAL_CLASSES, classify_hits,
                                                 classify_signals, group_components, identify_rfi_sources,
                                                 load_catalog)
from hyperseti.config import merge_config, resolve_config
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.io.hit_db import HitDatabase


def _row(
    f_start: float,
    drift_rate: float = 0.0,
    snr: float = 50.0,
    beam_idx: int = 0,
    hit_sk: float = 1.0,
    signal_extent: float = 12.0,
    comb_n_teeth: int = 1,
    comb_spacing_hz: float = np.nan,
    comb_acf_r: float = np.nan,
    comb_f_min: float | None = None,
    comb_f_max: float | None = None,
    comb_peak_cv: float = np.nan,
    telescope_id: int = 6,
) -> dict:
    flo = f_start if comb_f_min is None else comb_f_min
    fhi = f_start if comb_f_max is None else comb_f_max
    return {
        'f_start': f_start,
        'drift_rate': drift_rate,
        'snr': snr,
        'beam_idx': beam_idx,
        'hit_sk': hit_sk,
        'signal_extent': signal_extent,
        'duration': 292.0,
        'n_integration': 16,
        'comb_n_teeth': comb_n_teeth,
        'comb_spacing_hz': comb_spacing_hz,
        'comb_acf_r': comb_acf_r,
        'comb_f_min': flo,
        'comb_f_max': fhi,
        'comb_bw_hz': abs(fhi - flo) * 1e6,
        'comb_tcorr': np.nan,
        'comb_peak_cv': comb_peak_cv,
        'telescope_id': telescope_id,
    }


# ---------------------------------------------------------------- grouping


def test_group_components_cross_gulp_combs_and_multibeam():
    df = pd.DataFrame([
        # GPS Sat A spanning 3 adjacent gulps (~2 MHz) at dr ~ -0.49 Hz/s, beam 0
        _row(1574.5, -0.49, 400.0, beam_idx=0, comb_n_teeth=600, comb_spacing_hz=1000.0, comb_acf_r=0.7,
             comb_f_min=1574.1, comb_f_max=1574.8),
        _row(1575.3, -0.47, 900.0, beam_idx=0, comb_n_teeth=700, comb_spacing_hz=1000.2, comb_acf_r=0.75,
             comb_f_min=1574.9, comb_f_max=1575.6),
        _row(1576.1, -0.49, 500.0, beam_idx=0, comb_n_teeth=650, comb_spacing_hz=999.8, comb_acf_r=0.72,
             comb_f_min=1575.7, comb_f_max=1576.4),
        # Overlapping Galileo Sat B in the SAME band at different drift (-0.20 Hz/s), beam 0
        _row(1575.4, -0.20, 300.0, beam_idx=0, comb_n_teeth=800, comb_spacing_hz=250.0, comb_acf_r=0.6,
             comb_f_min=1574.8, comb_f_max=1576.0),
        # Same GPS drift & frequency but in beam 1 -> must NOT merge with beam 0
        _row(1575.3, -0.49, 200.0, beam_idx=1, comb_n_teeth=500, comb_spacing_hz=1000.0, comb_acf_r=0.7,
             comb_f_min=1574.9, comb_f_max=1575.6),
    ])
    g = group_components(df)
    # Rows 0, 1, 2 share one component_id
    assert g.loc[0, 'component_id'] == g.loc[1, 'component_id'] == g.loc[2, 'component_id']
    assert g.loc[0, 'component_n_hits'] == 3
    assert g.loc[0, 'component_n_tones'] == 1950
    assert g.loc[0, 'component_bw_hz'] == pytest.approx(2.3e6, rel=1e-4)
    # Row 3 (different drift) and Row 4 (different beam) are distinct components
    assert g.loc[3, 'component_id'] != g.loc[0, 'component_id']
    assert g.loc[4, 'component_id'] != g.loc[0, 'component_id']
    assert g.loc[3, 'component_id'] != g.loc[4, 'component_id']


def test_group_components_sparse_sidebands_vs_distant_tones():
    df = pd.DataFrame([
        # Voyager 1 carrier + ±22.5 kHz sidebands at dr = -0.367 Hz/s
        _row(8419.5427, -0.367, 1095.0),
        _row(8419.5651, -0.367, 124.5),
        _row(8419.5201, -0.367, 120.6),
        # Unrelated tone 500 kHz away at the same drift rate -> must stay separate
        _row(8420.0500, -0.367, 45.0),
    ])
    g = group_components(df, sparse_gap_khz=50.0)
    assert g.loc[0, 'component_id'] == g.loc[1, 'component_id'] == g.loc[2, 'component_id']
    assert g.loc[0, 'component_n_hits'] == 3
    assert g.loc[3, 'component_id'] != g.loc[0, 'component_id']


# ---------------------------------------------------------------- morphology


def test_classify_signals_all_morphologies():
    df = pd.DataFrame([
        # 0: Pure CW tone
        _row(1420.400, 0.5, 80.0, hit_sk=0.8, signal_extent=15.0),
        # 1: Impulsive narrowband
        _row(1421.000, 0.0, 60.0, hit_sk=40.0, signal_extent=10.0),
        # 2-4: Carrier + symmetric ±22.5 kHz sidebands (Voyager-like)
        _row(8419.5427, -0.367, 1095.0, hit_sk=2.3, signal_extent=30.0),
        _row(8419.5651, -0.367, 124.5, hit_sk=5.7, signal_extent=300.0),
        _row(8419.5201, -0.367, 120.6, hit_sk=4.6, signal_extent=300.0),
        # 5-6: 2-FSK pair (equal power, 500 Hz shift)
        _row(1450.0000, 0.2, 50.0, hit_sk=1.2, signal_extent=12.0),
        _row(1450.0005, 0.2, 48.0, hit_sk=1.1, signal_extent=12.0),
        # 7-10: 4-FSK quad (equal power, 250 Hz uniform spacing)
        _row(1460.00000, -0.1, 42.0, hit_sk=1.0, signal_extent=10.0),
        _row(1460.00025, -0.1, 44.0, hit_sk=1.0, signal_extent=10.0),
        _row(1460.00050, -0.1, 41.0, hit_sk=1.0, signal_extent=10.0),
        _row(1460.00075, -0.1, 43.0, hit_sk=1.0, signal_extent=10.0),
        # 11: PRN / CDMA comb (periodic 1 kHz, variable tooth amplitudes CV=1.3)
        _row(1575.42, -0.49, 1500.0, hit_sk=2.5, signal_extent=80.0,
             comb_n_teeth=600, comb_spacing_hz=1000.0, comb_acf_r=0.70,
             comb_f_min=1574.9, comb_f_max=1575.9, comb_peak_cv=1.30),
        # 12: Deterministic clock comb (periodic 1 kHz, uniform amplitudes CV=0.05, low SK)
        _row(1480.00, 0.0, 200.0, hit_sk=0.4, signal_extent=10.0,
             comb_n_teeth=400, comb_spacing_hz=1000.0, comb_acf_r=0.98,
             comb_f_min=1479.8, comb_f_max=1480.2, comb_peak_cv=0.05),
        # 13: Non-periodic dense FDMA multi-carrier pack
        _row(1552.00, 0.0, 900.0, hit_sk=45.0, signal_extent=12.0,
             comb_n_teeth=2000, comb_spacing_hz=np.nan, comb_acf_r=0.08,
             comb_f_min=1551.5, comb_f_max=1552.5, comb_peak_cv=1.1),
        # 14: Geostationary bursty narrowband 100 Hz FDMA pack
        _row(1534.50, 0.0, 350.0, hit_sk=60.0, signal_extent=12.0,
             comb_n_teeth=1800, comb_spacing_hz=100.0, comb_acf_r=0.68,
             comb_f_min=1534.0, comb_f_max=1535.0, comb_peak_cv=0.81),
        # 15: Wideband TDMA burst (Iridium-like)
        _row(1620.00, -8.5, 140.0, hit_sk=400.0, signal_extent=1200.0),
        # 16: Wideband low-SK continuum (suppressed-carrier BPSK/QPSK)
        _row(1490.00, 0.0, 90.0, hit_sk=0.9, signal_extent=8000.0),
    ])
    res = classify_signals(df)
    assert set(res['signal_class']).issubset(set(SIGNAL_CLASSES))
    assert res.loc[0, 'signal_class'] == 'CW_TONE'
    assert res.loc[1, 'signal_class'] == 'IMPULSIVE_NARROWBAND'
    assert list(res.loc[2:4, 'signal_class']) == ['CARRIER_SIDEBANDS'] * 3
    assert float(res.loc[2, 'component_spacing_hz']) == pytest.approx(22500.0, abs=300.0)
    assert list(res.loc[5:6, 'signal_class']) == ['M_FSK', 'M_FSK']
    assert float(res.loc[5, 'component_spacing_hz']) == pytest.approx(500.0, abs=1.0)
    assert list(res.loc[7:10, 'signal_class']) == ['M_FSK'] * 4
    assert float(res.loc[7, 'component_spacing_hz']) == pytest.approx(250.0, abs=1.0)
    assert res.loc[11, 'signal_class'] == 'PRN_CDMA_COMB'
    assert res.loc[12, 'signal_class'] == 'CLOCK_COMB'
    assert res.loc[13, 'signal_class'] == 'FDMA_MULTICARRIER'
    assert res.loc[14, 'signal_class'] == 'FDMA_MULTICARRIER'
    assert res.loc[15, 'signal_class'] == 'TDMA_BURST'
    assert res.loc[16, 'signal_class'] == 'WIDEBAND_CONTINUUM'


# ---------------------------------------------------------------- RFI source catalog matching


def test_identify_rfi_sources_disambiguates_gnss_and_protects_cw_eti():
    df = pd.DataFrame([
        # 0: GPS L1 C/A (1575.42 MHz, 1 kHz comb, MEO drift)
        _row(1575.42, -0.49, 1200.0, hit_sk=2.5, signal_extent=80.0,
             comb_n_teeth=600, comb_spacing_hz=1000.0, comb_acf_r=0.70,
             comb_f_min=1574.9, comb_f_max=1575.9, comb_peak_cv=1.3),
        # 1: Galileo E1 OS (same 1575.42 MHz band, 250 Hz comb!)
        _row(1575.42, -0.20, 400.0, hit_sk=3.0, signal_extent=80.0,
             comb_n_teeth=900, comb_spacing_hz=250.0, comb_acf_r=0.60,
             comb_f_min=1574.9, comb_f_max=1575.9, comb_peak_cv=1.1),
        # 2: GLONASS L1 (1605 MHz, 1 kHz comb, MEO drift)
        _row(1605.00, -0.61, 4000.0, hit_sk=12.0, signal_extent=90.0,
             comb_n_teeth=1500, comb_spacing_hz=1000.0, comb_acf_r=0.95,
             comb_f_min=1604.2, comb_f_max=1605.8, comb_peak_cv=1.25),
        # 3: BeiDou B1I (1561.1 MHz, dense non-periodic pack, MEO drift)
        _row(1561.10, -0.44, 300.0, hit_sk=40.0, signal_extent=55.0,
             comb_n_teeth=420, comb_spacing_hz=np.nan, comb_acf_r=0.22,
             comb_f_min=1560.5, comb_f_max=1561.7, comb_peak_cv=0.6),
        # 4: Inmarsat L-band (1552 MHz, zero-drift bursty FDMA)
        _row(1552.20, 0.005, 1500.0, hit_sk=45.0, signal_extent=12.0,
             comb_n_teeth=3000, comb_spacing_hz=100.0, comb_acf_r=0.68,
             comb_f_min=1551.8, comb_f_max=1552.6, comb_peak_cv=0.9),
        # 5: Iridium (1620 MHz, TDMA burst)
        _row(1620.50, -8.50, 140.0, hit_sk=400.0, signal_extent=1200.0),
        # 6: Genuine steady CW ETI right inside GPS L1 band! Must NOT be tagged as GPS!
        _row(1575.50, -0.49, 45.0, hit_sk=0.95, signal_extent=12.0),
        # 7: Genuine steady CW ETI at high drift inside GPS L1 band! Must NOT be tagged!
        _row(1575.30, +2.80, 35.0, hit_sk=1.05, signal_extent=60.0),
        # 8: Galileo E1 whose ACF reported 9x harmonic (2250 Hz = 9 * 250 Hz) -> still matches GALILEO_E1_OS!
        _row(1574.50, -0.22, 100.0, hit_sk=5.0, signal_extent=80.0,
             comb_n_teeth=500, comb_spacing_hz=2250.0, comb_acf_r=0.55,
             comb_f_min=1572.5, comb_f_max=1576.0, comb_peak_cv=1.2),
    ])
    res = classify_hits(df, catalogs='satellites')
    assert res.loc[0, 'rfi_source'] == 'GPS_L1_CA'
    assert res.loc[0, 'rfi_category'] == 'GNSS'
    assert float(res.loc[0, 'rfi_source_confidence']) == pytest.approx(1.0)
    assert res.loc[1, 'rfi_source'] == 'GALILEO_E1_OS'
    assert res.loc[2, 'rfi_source'] == 'GLONASS_L1_OF'
    assert res.loc[3, 'rfi_source'] == 'BEIDOU_B1I'
    assert res.loc[4, 'rfi_source'] == 'INMARSAT_L'
    assert res.loc[4, 'rfi_category'] == 'GEO_MSS'
    assert res.loc[5, 'rfi_source'] == 'IRIDIUM'
    assert res.loc[5, 'rfi_category'] == 'LEO_MSS'
    # Both steady CW ETI signals inside GPS L1 must remain untagged!
    assert res.loc[6, 'rfi_source'] == '' and float(res.loc[6, 'rfi_source_confidence']) == 0.0
    assert res.loc[7, 'rfi_source'] == '' and float(res.loc[7, 'rfi_source_confidence']) == 0.0
    # Harmonic multiple (2250 Hz = 9*250 Hz) identifies Galileo E1 with slightly reduced confidence
    assert res.loc[8, 'rfi_source'] == 'GALILEO_E1_OS'
    assert 0.8 <= float(res.loc[8, 'rfi_source_confidence']) < 1.0


def test_custom_yaml_and_csv_catalogs_with_telescope_scope(tmp_path):
    yaml_cat = tmp_path / 'site_local.yaml'
    yaml_cat.write_text(
        "name: gbt_local\n"
        "telescope: GBT\n"
        "sources:\n"
        "  - id: GBT_LOCAL_CLOCK\n"
        "    category: SITE_RFI\n"
        "    f_lo_mhz: 1410.0\n"
        "    f_hi_mhz: 1415.0\n"
        "    morphology: [CLOCK_COMB]\n"
        "    comb_spacing_hz: 500.0\n"
        "    spacing_tol_hz: 5.0\n"
    )
    csv_cat = tmp_path / 'extra.csv'
    csv_cat.write_text(
        "id,category,f_lo_mhz,f_hi_mhz,morphology,comb_spacing_hz\n"
        "CUSTOM_BEACON,BEACON,1430.0,1431.0,CW_TONE,\n"
    )

    df = pd.DataFrame([
        _row(1412.0, 0.0, 200.0, hit_sk=0.5, comb_n_teeth=200, comb_spacing_hz=500.0,
             comb_acf_r=0.95, comb_f_min=1411.8, comb_f_max=1412.2, comb_peak_cv=0.04, telescope_id=6),
        _row(1430.5, 0.1, 60.0, hit_sk=1.0, telescope_id=6),
    ])
    # Matching telescope (GBT = 6)
    res_gbt = classify_hits(df, catalogs=[str(yaml_cat), str(csv_cat)], telescope='GBT')
    assert res_gbt.loc[0, 'rfi_source'] == 'GBT_LOCAL_CLOCK'
    assert res_gbt.loc[1, 'rfi_source'] == 'CUSTOM_BEACON'

    # Non-matching telescope (Parkes = 4): GBT catalog must not match, global CSV still matches
    res_pks = classify_hits(df, catalogs=[str(yaml_cat), str(csv_cat)], telescope='Parkes')
    assert res_pks.loc[0, 'rfi_source'] == ''
    assert res_pks.loc[1, 'rfi_source'] == 'CUSTOM_BEACON'

    with pytest.raises(FileNotFoundError):
        load_catalog('nonexistent_catalog_xyz')


def test_classification_config_empty_table_and_hit_db_roundtrip(tmp_path):
    cfg = merge_config()
    assert cfg['classification']['enabled'] is True
    assert cfg['classification']['catalogs'] == 'satellites'
    assert resolve_config(None, classification=False)['classification']['enabled'] is False
    assert resolve_config(None, classification=None)['classification']['enabled'] is False
    assert resolve_config(None, classification=['satellites', 'spacecraft'])['classification']['catalogs'] == [
        'satellites', 'spacecraft'
    ]

    # Empty hit table preserves all classification columns
    empty = classify_hits(pd.DataFrame(columns=['f_start', 'drift_rate', 'snr']))
    for col in CLASSIFICATION_COLUMNS:
        assert col in empty.columns
    assert len(empty) == 0

    # Parquet HitDatabase roundtrip
    df = pd.DataFrame([
        {
            **_row(1575.42, -0.49, 1200.0, hit_sk=2.5, signal_extent=80.0,
                   comb_n_teeth=600, comb_spacing_hz=1000.0, comb_acf_r=0.70,
                   comb_f_min=1574.9, comb_f_max=1575.9, comb_peak_cv=1.3),
            'channel_idx': np.int32(1000), 'gulp_channel_idx': np.int32(1000),
            'driftrate_idx': np.int32(10), 'gulp_idx': np.int64(1), 'gulp_size': np.int64(65536),
            'boxcar_size': np.int32(1),
        }
    ])
    classified = classify_hits(df, catalogs='satellites')
    db_path = tmp_path / 'cls.hitdb'
    with HitDatabase(db_path, mode='w') as db:
        db.add_obs('obs1', classified)
    with HitDatabase(db_path, mode='r') as db:
        loaded = db.get_obs('obs1')
    for col in CLASSIFICATION_COLUMNS:
        assert col in loaded.columns
    assert loaded.loc[0, 'signal_class'] == 'PRN_CDMA_COMB'
    assert loaded.loc[0, 'rfi_source'] == 'GPS_L1_CA'


# ---------------------------------------------------------------- GPU end-to-end test


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_find_et_voyager_grouped_as_carrier_sidebands_and_identified():
    from hyperseti import find_et
    from hyperseti.test_data import voyager_h5

    with find_et(voyager_h5, threshold=15.0, max_dd=4.0, verbose=False,
                 classification=['satellites', 'spacecraft']) as hb:
        hits = hb.hit_table.copy()

    # Carrier and +/-22.5 kHz sidebands; finer grids with exact smearing can also catch the faint -67.7 kHz 3rd harmonic
    assert 3 <= len(hits) <= 4
    # All detected Voyager tones grouped into 1 component
    assert hits['component_id'].nunique() == 1
    assert (hits['component_n_hits'] == len(hits)).all()
    assert (hits['signal_class'] == 'CARRIER_SIDEBANDS').all()
    assert float(hits.iloc[0]['component_spacing_hz']) == pytest.approx(22500.0, abs=400.0)
    assert (hits['rfi_source'] == 'VOYAGER_1_XBAND').all()
    assert (hits['rfi_category'] == 'SPACECRAFT').all()
    assert float(hits.iloc[0]['rfi_source_confidence']) >= 0.9

    # Disabling classification omits classification columns
    with find_et(voyager_h5, threshold=15.0, max_dd=4.0, verbose=False, classification=False) as hb_off:
        assert 'signal_class' not in hb_off.hit_table.columns
        assert 'rfi_source' not in hb_off.hit_table.columns


@pytest.mark.parametrize('spacing_hz, expected', [(1000.0, 'GPS_L2C'), (50.0, 'GPS_L2C'), (300.0, 'GPS_L2C'),
                                                  (333.0, ''), (425.0, ''), (575.0, '')])
def test_harmonics_of_a_small_spacing_do_not_match_everything(spacing_hz, expected):
    hits = pd.DataFrame([dict(f_start=1227.6, drift_rate=0.4, snr=50.0, hit_sk=1.0, signal_extent=10.0,
                              comb_n_teeth=50, comb_spacing_hz=spacing_hz, comb_acf_r=0.5,
                              comb_f_min=1227.0, comb_f_max=1228.0, comb_peak_cv=0.9)])
    assert classify_hits(hits)['rfi_source'].iloc[0] == expected


def test_directory_does_not_hide_bundled_catalog(tmp_path, monkeypatch):
    (tmp_path / 'satellites').mkdir()
    monkeypatch.chdir(tmp_path)
    assert load_catalog('satellites')[0]['name'] == 'satellites'


def test_classify_csv_subcarrier_pipe_and_null_telescope(tmp_path):
    csv_path = tmp_path / 'cat.csv'
    csv_path.write_text(
        'name,category,f_min_mhz,f_max_mhz,subcarrier_hz\n'
        'TestSat,satellite,1419.0,1421.0,22500|45000\n'
    )
    loaded = load_catalog(str(csv_path))
    assert loaded[0]['sources'][0]['subcarrier_hz'] == [22500.0, 45000.0]

    hits = pd.DataFrame({
        'f_start': [1420.0, 1420.0001],
        'drift_rate': [0.0, 0.0],
        'snr': [20.0, 20.0],
        'telescope_id': [4, 4],     # Parkes (not GBT=6)
    })
    cat = {
        'name': 'gbt_only',
        'telescope': 'GBT',
        'sources': [{'name': 'LocalRFI', 'category': 'local', 'f_min_mhz': 1419.0,
                     'f_max_mhz': 1421.0, 'telescope': None}],
    }
    res = identify_rfi_sources(hits, catalogs=cat)
    assert (res['rfi_source'] == '').all()


def _group_one_pair_at_a_time(df, drift_tol=0.05, comb_gap=1.0, sparse_gap=0.05, spacing_tol=15.0):
    """Slow but simple component grouping, to check group_components() against."""
    comp = list(range(len(df)))
    rows = df.to_dict('records')
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            comb = a['comb_n_teeth'] > 1
            if a['f_start'] > b['f_start'] or a['beam_idx'] != b['beam_idx'] or comb != (b['comb_n_teeth'] > 1):
                continue
            tol = max(drift_tol, 0.08 * max(abs(a['drift_rate']), abs(b['drift_rate']))) if comb else drift_tol
            linked = abs(a['drift_rate'] - b['drift_rate']) <= tol
            if comb:
                linked = linked and b['comb_f_min'] - a['comb_f_max'] <= comb_gap
                lo, hi = sorted((a['comb_spacing_hz'], b['comb_spacing_hz']))
                if np.isfinite(lo) and np.isfinite(hi) and hi - lo > spacing_tol:
                    m = round(hi / lo)
                    linked = linked and m in (2, 3) and abs(hi - m * lo) <= m * spacing_tol
            else:
                linked = linked and b['f_start'] - a['f_start'] <= sparse_gap
            if linked:
                comp = [comp[i] if c == comp[j] else c for c in comp]
    return comp


@pytest.mark.parametrize('link_pairs', [7, 1 << 22])
def test_group_components_matches_pairwise_grouping(monkeypatch, link_pairs):
    """Components must be those of a pair-by-pair comparison, whatever the number of pairs compared at once."""
    from hyperseti.processing.classification import classify
    monkeypatch.setattr(classify, 'LINK_PAIRS', link_pairs)
    rng = np.random.default_rng(5)
    for _ in range(10):
        n = 60
        comb = rng.random(n) < 0.4
        f = 1400 + np.sort(rng.random(n)) * 2
        df = pd.DataFrame({
            'f_start': f, 'drift_rate': rng.normal(0, 0.1, n), 'snr': rng.exponential(20, n),
            'beam_idx': rng.integers(0, 2, n), 'comb_n_teeth': np.where(comb, 5, 1),
            'comb_f_min': np.where(comb, f, np.nan), 'comb_f_max': np.where(comb, f + 0.01, np.nan),
            'comb_spacing_hz': np.where(comb & (rng.random(n) < 0.8), rng.choice([100., 200., 290., 1000.], n), np.nan),
        })
        got = group_components(df)['component_id'].to_numpy()
        want = np.array(_group_one_pair_at_a_time(df))
        np.testing.assert_array_equal(got[:, None] == got, want[:, None] == want)
        # Numbered by the S/N of the strongest member
        assert (df['snr'].groupby(got).max().diff().dropna() <= 0).all()
