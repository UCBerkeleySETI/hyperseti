"""Regression tests for config resolution, screening rules, CLI overrides and multi-file searches."""
import os
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
import yaml

from hyperseti import pipeline
from hyperseti.cadence import run_cadence
from hyperseti.cli.check_config import cmd_tool as check_config_tool
from hyperseti.config import (DEFAULT_CONFIG, check_config_files, config_warnings, default_config,
                              merge_config, on_off_configs, resolve_config)
from hyperseti.cli.findET import build_config, build_parser
from hyperseti.pipeline import survey
from hyperseti.processing.screening import SCREEN_FLAGS, load_rules, screen_hits


def _cli_config(*args):
    return build_config(build_parser().parse_args(['x.h5', *args]))


def _hits(**cols):
    base = {'f_start': [1450.0, 1451.0], 'drift_rate': [0.0, 1.0], 'snr': [20.0, 30.0]}
    return pd.DataFrame({**base, **cols})


# ------------------------------------------------------------------ shorthands

def test_true_is_not_a_number():
    with pytest.raises(ValueError, match='blank_extrema.threshold'):
        merge_config({'preprocess': {'blank_extrema': True}})
    assert merge_config({'preprocess': {'blank_extrema': 30}})['preprocess']['blank_extrema']['threshold'] == 30
    edges = merge_config({'preprocess': {'preflag': {'edges': True}}})['preprocess']['preflag']['edges']
    assert edges == DEFAULT_CONFIG['preprocess']['preflag']['edges']


def test_normalize_method_shorthand():
    assert merge_config({'preprocess': {'normalize': 'std'}})['preprocess']['normalize']['method'] == 'std'
    assert default_config(normalize='std')['preprocess']['normalize']['method'] == 'std'


@pytest.mark.parametrize('conf', [
    {'hitsearch': {'boxcar_search': 4}},
    {'hitsearch': {'iterative_blanking': 8}},
    {'preprocess': {'normalize': 'sdt'}},
    {'preprocess': {'flagging': 3}},
])
def test_unusable_scalar_shorthand_is_an_error(conf):
    with pytest.raises(ValueError, match='Invalid hyperseti config'):
        merge_config(conf)


def test_bandpass_bool_override():
    assert default_config(bandpass=False)['preprocess']['normalize']['bandpass']['enabled'] is False
    assert default_config(bandpass=True) == default_config()


@pytest.mark.parametrize('step, option', [
    ('preprocess.normalize', 'bandpass.moving_median.n_points'),
    ('preprocess.preflag', 'edges.n_chan'),
    ('preprocess.dc_spike', 'padding'),
    ('hitsearch.iterative_blanking', 'padding'),
    ('classification', 'drift_tol'),
])
def test_set_option_leaves_step_disabled(step, option):
    cfg = resolve_config(None, set_values={f'{step}.enabled': False})
    cfg = resolve_config(cfg, set_values={f'{step}.{option}': 7})
    node = cfg
    for part in step.split('.'):
        node = node[part]
    assert node['enabled'] is False
    for part in option.split('.'):
        node = node[part]
    assert node == 7


def test_set_option_keeps_auto_dc_spike():
    assert resolve_config(None, set_values={'preprocess.dc_spike.padding': 4})['preprocess']['dc_spike']['enabled'] == 'auto'


def test_set_values_and_mappings_that_enable_a_step():
    be = resolve_config(None, set_values={'preprocess.blank_extrema.threshold': 50})['preprocess']['blank_extrema']
    assert be['enabled'] is True
    assert resolve_config(None, set_values={'screening.rules': 'multibeam'})['screening']['enabled'] is True
    assert resolve_config(None, set_values={'hitsearch.boxcar_search': {'n_trials': 3}}
                          )['hitsearch']['boxcar_search'] == {'enabled': True, 'n_trials': 3}
    assert merge_config({'hitsearch': {'boxcar_search': {'n_trials': 3}}})['hitsearch']['boxcar_search']['enabled'] is True


# ------------------------------------------------------------------ validation and warnings

def test_invalid_ranges_type_is_reported_with_other_errors():
    with pytest.raises(ValueError, match='(?s)preflag.ranges.*hitsearch.threshold'):
        merge_config({'preprocess': {'preflag': {'ranges': 5}}, 'hitsearch': {'threshold': -1}})


@pytest.mark.parametrize('val', [float('nan'), float('inf')])
def test_non_finite_numbers_are_invalid(val):
    with pytest.raises(ValueError, match='must be finite'):
        default_config(threshold=val)


def test_blanking_warnings():
    assert config_warnings(default_config(n_blank=1)) == []
    for blanking in (False, {'max_iter': 1}):
        msgs = config_warnings(merge_config({'hitsearch': {
            'iterative_blanking': blanking, 'comb_blanking': {'min_cluster_hits': 3}}}))
        assert any('comb_blanking' in m for m in msgs)


@pytest.mark.parametrize('pipeline, expected', [
    ({'blank_hits': True, 'n_blank': 8}, (True, 8, 8)),
    ({'blank_hits': {'padding': 4}, 'n_blank': 6}, (True, 6, 4)),
    ({'blank_hits': {'n_blank': 3, 'padding': 4}, 'n_blank': 6}, (True, 3, 4)),
    ({'blank_hits': False, 'n_blank': 8}, (False, 4, 8)),
    ({'n_blank': 1}, (False, 1, 8)),
])
def test_legacy_blank_hits_with_n_blank(pipeline, expected):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        ib = merge_config({'pipeline': pipeline})['hitsearch']['iterative_blanking']
    assert (ib['enabled'], ib['max_iter'], ib['padding']) == expected


# ------------------------------------------------------------------ files a config refers to

@pytest.mark.parametrize('conf, message', [
    ({'screening': 'gbt_setcore2'}, 'screening.rules'),
    ({'screening': {'rules': {'multibeam': {'min_beam': 3}}}}, 'min_beam'),
    ({'classification': 'satelites'}, 'classification.catalogs'),
    ({'observation': {'telescope': 'GBTT'}}, 'observation.telescope'),
    ({'preprocess': {'preflag': {'file': 'no_such_list'}}}, 'preprocess.preflag'),
])
def test_check_config_files(conf, message, tmp_path, capsys):
    cfg = merge_config(conf)
    with pytest.raises(ValueError, match=message):
        check_config_files(cfg)
    path = tmp_path / 'bad.yaml'
    path.write_text(yaml.safe_dump(conf))
    with pytest.raises(SystemExit) as exc:
        check_config_tool([str(path), '--no-color'])
    assert exc.value.code == 1
    assert message in capsys.readouterr().err


def test_check_config_files_ignores_disabled_steps():
    check_config_files(merge_config({'screening': {'enabled': False, 'rules': 'missing'},
                                     'classification': {'enabled': False, 'catalogs': 'missing'}}))
    for preset in ('standard', 'cadence', 'gbt', 'wideband'):
        check_config_files(default_config(preset))


def test_check_config_directory_and_max_hint(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        check_config_tool([str(tmp_path)])
    assert exc.value.code == 1
    capsys.readouterr()
    check_config_tool(['--explain', 'hitsearch.comb_blanking.max_blank_frac', '--no-color'])
    assert '<= 1.0' in capsys.readouterr().out


# ------------------------------------------------------------------ findET options

def test_cli_overlap_defaults_to_config():
    assert build_parser().parse_args(['x.h5']).n_overlap is None
    assert build_parser().parse_args(['x.h5', '--n-overlap', '64']).n_overlap == 64


def test_cli_screening_and_set_values(tmp_path):
    scr = _cli_config('--screening', 'gbt_seticore2', '--set', 'screening.drop=true')['screening']
    assert scr['drop'] is True and scr['rules'] == 'gbt_seticore2'
    assert _cli_config('--screening', 'gbt_seticore2', '--set', 'screening.rules=multibeam')['screening']['rules'] == 'multibeam'
    path = tmp_path / 'c.yaml'
    path.write_text('screening: {rules: gbt_seticore2, drop: true}\n')
    assert _cli_config('-c', str(path), '--screening', 'multibeam')['screening']['drop'] is True
    assert _cli_config('--screening', 'multibeam', '--screening-drop')['screening']['drop'] is True
    assert resolve_config(str(path), screening='multibeam')['screening']['drop'] is True


# ------------------------------------------------------------------ screening

def test_bundled_rules_not_shadowed_by_directory(tmp_path, monkeypatch):
    (tmp_path / 'multibeam').mkdir()
    monkeypatch.chdir(tmp_path)
    assert load_rules('multibeam')['name'] == 'multibeam'


def test_load_rules_rejects_malformed_rule_sets(tmp_path):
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


# ------------------------------------------------------------------ multi-file searches

def test_on_off_configs():
    kwargs = {'threshold': 30, 'set_values': {'dedoppler.max_dd': 2.0}, 'gulp_size': 1024, 'prefetch': False}
    on, off, remaining = on_off_configs(None, 8, kwargs)
    assert (on['hitsearch']['threshold'], off['hitsearch']['threshold']) == (30, 8)
    assert on['dedoppler']['max_dd'] == off['dedoppler']['max_dd'] == 2.0
    assert on['dedoppler']['plan'] == 'optimal'            # the cadence preset
    assert remaining == {'gulp_size': 1024, 'prefetch': False}
    assert set(kwargs) == {'threshold', 'set_values', 'gulp_size', 'prefetch'}
    on, off, _ = on_off_configs({'hitsearch': {'threshold': 12}}, None, {})
    assert on == off and on is not off


def test_run_cadence_off_threshold_beats_threshold_override(monkeypatch):
    seen = {}

    def fake_iter(filenames, per_file_configs=None, **kwargs):
        seen.update(configs=per_file_configs, kwargs=kwargs)
        raise RuntimeError('stop')

    monkeypatch.setattr(pipeline, 'iter_find_et', fake_iter)
    with pytest.raises(RuntimeError, match='stop'):
        run_cadence(['a.h5', 'b.h5'], pattern='AB', threshold=30, off_threshold=8)
    assert [c['hitsearch']['threshold'] for c in seen['configs']] == [30, 8]
    assert 'threshold' not in seen['kwargs']


def test_duplicate_names_are_rejected_before_searching(tmp_path, monkeypatch):
    def no_search(*args, **kwargs):
        raise AssertionError('searched')

    monkeypatch.setattr(survey, '_search_file', no_search)
    files = ['x/obs.h5', 'y/obs.h5']
    db = str(tmp_path / 'o.hitdb')
    with pytest.raises(ValueError, match="observation 'obs.h5'"):
        survey.find_et_batch(files, filename_out=db)
    with pytest.raises(ValueError, match="observation 'obs.h5'"):
        run_cadence(files, pattern='AB', filename_out=db)
    with pytest.raises(ValueError, match='output file'):
        list(survey.iter_find_et(['obs.h5', 'obs.fil'], out_dir=str(tmp_path / 'out'), per_file_type='csv'))
    assert not os.path.exists(db)


def test_run_cadence_rejects_on_error_skip():
    with pytest.raises(ValueError, match='on_error'):
        run_cadence(['a.h5', 'b.h5'], pattern='AB', on_error='skip')


def test_failed_search_cancels_queued_files(monkeypatch):
    searched = []
    failed = threading.Event()

    def fake_search(filename, *args):
        searched.append(filename)
        if filename == 'bad.h5':
            failed.set()
            raise RuntimeError('bad file')
        failed.wait(10)
        threading.Event().wait(0.2)
        return {'filename': filename, 'hits': None, 'config': {}, 'elapsed': 0.0, 'gpu': 0}

    pytest.importorskip('cupy')         # iter_find_et imports the pipeline for several GPUs
    monkeypatch.setattr(survey, '_search_file', fake_search)
    monkeypatch.setattr(survey, 'ProcessPoolExecutor',
                        lambda max_workers, **kwargs: ThreadPoolExecutor(max_workers))
    files = ['bad.h5'] + [f'{i}.h5' for i in range(20)]
    with pytest.raises(RuntimeError, match='bad file'):
        list(survey.iter_find_et(files, gpu_id=[0, 1]))
    assert len(searched) < 10
