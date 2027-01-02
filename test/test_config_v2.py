"""Tests for config schema v2 machinery: 'auto' values, migrations, method blocks, --set,
no-op warnings, and the hyperseti_check_config display (flow, folding, --explain, --template)."""
import io
import warnings
from copy import deepcopy

import pytest
import yaml

from hyperseti.cli.check_config import Style, build_parser, check, render_config
from hyperseti.config import (CONFIG_PRESETS, DEFAULT_CONFIG, LEGACY_MOVES, V1_MOVES, apply_set_values, config_warnings,
                              default_config, is_auto, load_config, load_config_schema, merge_config, migrate_config,
                              none_if_auto, parse_set_values, resolve_config, schema_defaults, schema_node,
                              validate_config)


def _run(argv):
    ns = build_parser().parse_args(argv + ['--no-color'])
    out, err = io.StringIO(), io.StringIO()
    return check(ns, out, err), out.getvalue(), err.getvalue()


def _auto_fields(spec=None, path=''):
    """Dotted paths of every schema field that takes 'auto'."""
    out = []
    if spec is None:
        for sec, sspec in load_config_schema()['sections'].items():
            out += _auto_fields(sspec, f"{sec}.")
        return out
    for key, child in {**spec.get('fields', {}), **spec.get('methods', {})}.items():
        if 'fields' in child or 'methods' in child:
            out += _auto_fields(child, f"{path}{key}.")
        elif 'auto' in (child['type'] if isinstance(child['type'], list) else [child['type']]):
            out.append(f"{path}{key}")
    return out


# ---------------------------------------------------------------- 'auto' values

def test_schema_version_and_parity():
    assert load_config_schema()['version'] == 2
    assert schema_defaults() == DEFAULT_CONFIG
    for name, cfg in CONFIG_PRESETS.items():
        validate_config(cfg)


def test_auto_helpers():
    assert is_auto('auto') and is_auto(None) and not is_auto(0) and not is_auto('autox')
    assert none_if_auto('auto') is None and none_if_auto(5) == 5


@pytest.mark.parametrize('path', _auto_fields())
def test_null_is_an_alias_for_auto(path):
    parent_path, leaf = path.rsplit('.', 1)
    cfg = merge_config(apply_set_values({}, {path: None}))
    node = cfg
    for part in parent_path.split('.'):
        node = node[part]
    assert node[leaf] == 'auto'
    # The literal string 'auto' validates; other strings do not unless the field takes str
    merge_config(apply_set_values({}, {path: 'auto'}))
    spec = schema_node(path)
    if 'str' not in spec['type']:
        with pytest.raises(ValueError, match='must be'):
            merge_config(apply_set_values({}, {path: 'automatic'}))


def test_derived_defaults_are_auto():
    expected = {'observation.nfpc', 'observation.telescope', 'preprocess.dc_spike.dc_bin',
                'preprocess.dc_spike.enabled', 'preprocess.dc_spike.n_chan',
                'preprocess.normalize.bandpass.moving_median.window_size',
                'preprocess.normalize.bandpass.moving_average.window_size', 'dedoppler.min_dd', 'dedoppler.plan',
                'hitsearch.min_fdistance', 'pipeline.gulp_size', 'pipeline.n_overlap',
                'preprocess.flagging.iqrm.radius', 'preprocess.flagging.sumthreshold.window_size'}
    assert set(_auto_fields()) == expected
    for path in expected:
        assert schema_node(path)['default'] == 'auto', path


def test_min_dd_auto_rules():
    with pytest.raises(ValueError, match="min_dd' is 'auto'"):
        merge_config({'dedoppler': {'max_dd': -1.0}})
    assert merge_config({'dedoppler': {'max_dd': -1.0, 'min_dd': -3.0}})['dedoppler']['min_dd'] == -3.0


# ---------------------------------------------------------------- migrations

def test_canonical_configs_pass_through_unchanged():
    for cfg in (DEFAULT_CONFIG, *CONFIG_PRESETS.values()):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert migrate_config(cfg) == cfg
    assert migrate_config(None) == {}


# Legacy input -> (canonical dotted path, expected value). Covers every LEGACY_MOVES and
# V1_MOVES entry and the custom migrations (1.x keys chain through the schema v1 layout).
LEGACY_CASES = {
    # hyperseti 1.x keys
    'preprocess.bandpass_n_points': ({'preprocess': {'bandpass_n_points': 5000}},
                                     'preprocess.normalize.bandpass.moving_median.n_points', 5000),
    'preprocess.bandpass_window': ({'preprocess': {'bandpass_window': 64}},
                                   'preprocess.normalize.bandpass.moving_median.window_size', 64),
    'preprocess.noise': ({'preprocess': {'noise': 'std'}}, 'preprocess.normalize.method', 'std'),
    'preprocess.blank_edges.coarse_only': ({'preprocess': {'blank_edges': {'n_chan': 16, 'coarse_only': False}}},
                                           'preprocess.preflag.edges', {'n_chan': 16, 'mode': 'gulp'}),
    'preprocess.blk_sk': ({'preprocess': {'blk_sk': True}}, 'preprocess.block_sk.enabled', True),
    'hitsearch.merge_boxcar_trials': ({'hitsearch': {'merge_boxcar_trials': False}},
                                      'hitsearch.merge_duplicates', False),
    'preprocess.poly_fit': ({'preprocess': {'poly_fit': 3}}, 'preprocess.normalize.bandpass',
                            {**DEFAULT_CONFIG['preprocess']['normalize']['bandpass'], 'method': 'poly',
                             'poly': {'order': 3}}),
    'pipeline.n_blank': ({'pipeline': {'n_blank': 1}}, 'hitsearch.iterative_blanking.enabled', False),
    'sk_flag (top level)': ({'sk_flag': {'n_sigma': 4}}, 'preprocess.flagging.sk.n_sigma_lower', 4),
    # schema v1 (2.0.0 development) keys
    'preprocess.noise_model': ({'preprocess': {'noise_model': 'std'}}, 'preprocess.normalize.method', 'std'),
    'preprocess.blank_edges': ({'preprocess': {'blank_edges': 8}}, 'preprocess.preflag.edges.n_chan', 8),
    'pipeline.n_boxcar': ({'pipeline': {'n_boxcar': 4}}, 'dedoppler.boxcar_search',
                          {'enabled': True, 'n_trials': 4}),
    'pipeline.n_boxcar=1': ({'pipeline': {'n_boxcar': 1}}, 'dedoppler.boxcar_search',
                            {'enabled': False, 'n_trials': 10}),
    'hitsearch.boxcar_search': ({'hitsearch': {'boxcar_search': {'n_trials': 4}}}, 'dedoppler.boxcar_search',
                                {'enabled': True, 'n_trials': 4}),
    'hitsearch.boxcar_search (bool)': ({'hitsearch': {'boxcar_search': True}}, 'dedoppler.boxcar_search',
                                       {'enabled': True, 'n_trials': 10}),
    'pipeline.merge_boxcar_trials': ({'pipeline': {'merge_boxcar_trials': False}}, 'hitsearch.merge_duplicates', False),
    'pipeline.iterative_blanking': ({'pipeline': {'iterative_blanking': {'max_iter': 2}}},
                                    'hitsearch.iterative_blanking', {'enabled': True, 'max_iter': 2, 'padding': 8}),
    'output.barycentric': ({'output': {'barycentric': False}}, 'output.rest_frame', 'topocentric'),
    'preprocess.dc_spike.nfpc': ({'preprocess': {'dc_spike': {'nfpc': 1024}}}, 'observation.nfpc', 1024),
    'preprocess.blank_edges.nfpc': ({'preprocess': {'blank_edges': {'nfpc': 1024}}}, 'observation.nfpc', 1024),
    'output.telescope': ({'output': {'telescope': 'GBT'}}, 'observation.telescope', 'GBT'),
    'screening.telescope': ({'screening': {'telescope': 6}}, 'observation.telescope', 6),
    'preprocess.sk_flag': ({'preprocess': {'sk_flag': {'n_sigma': 5, 'pad_mask': False, 'flag_lower': False}}},
                           'preprocess.flagging', {**DEFAULT_CONFIG['preprocess']['flagging'], 'padding': 0,
                                                   'sk': {'n_sigma_upper': 5, 'n_sigma_lower': 5,
                                                          'flag_upper': True, 'flag_lower': False}}),
    'preprocess.sk_flag (bool)': ({'preprocess': {'sk_flag': False}}, 'preprocess.flagging.enabled', False),
    'bandpass.method null, poly_order 0': ({'preprocess': {'bandpass': None}},
                                           'preprocess.normalize.bandpass.enabled', False),
    'bandpass.method null, poly_order 2': ({'preprocess': {'bandpass': {'method': None, 'poly_order': 2}}},
                                           'preprocess.normalize.bandpass.method', 'poly'),
    'bandpass moving_average': ({'preprocess': {'bandpass': {'method': 'moving_average', 'n_points': 500,
                                                             'n_iter': 1}}},
                                'preprocess.normalize.bandpass.moving_average',
                                {'n_points': 500, 'window_size': 'auto', 'n_iter': 1, 'clip_sigma': 5.0}),
}


def _get(cfg, path):
    for part in path.split('.'):
        cfg = cfg[part]
    return cfg


def test_legacy_cases_cover_every_move():
    covered = {name.split(' ')[0].split('=')[0] for name in LEGACY_CASES}
    assert {m.old for m in LEGACY_MOVES + V1_MOVES} <= covered


@pytest.mark.parametrize('name', LEGACY_CASES)
def test_every_legacy_key_migrates_with_a_warning(name):
    raw, path, expected = LEGACY_CASES[name]
    with pytest.warns(DeprecationWarning, match='deprecated'):
        cfg = merge_config(raw)
    assert _get(cfg, path) == expected
    # The migrated config is canonical, and migrating it again changes nothing
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert migrate_config(cfg) == cfg


def test_new_key_wins_over_legacy_key():
    with pytest.warns(DeprecationWarning):
        cfg = merge_config({'preprocess': {'noise': 'std', 'normalize': {'method': 'mad'}}})
    assert cfg['preprocess']['normalize']['method'] == 'mad'
    with pytest.warns(DeprecationWarning):
        cfg = merge_config({'pipeline': {'iterative_blanking': {'max_iter': 2, 'padding': 3}},
                            'hitsearch': {'iterative_blanking': {'max_iter': 5}}})
    assert cfg['hitsearch']['iterative_blanking'] == {'enabled': True, 'max_iter': 5, 'padding': 3}


def test_old_boxcar_search_path_in_set_values():
    # A whole mapping enables the search; one option by dotted key does not, as at the new path
    for sec in ('hitsearch', 'dedoppler'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            whole = resolve_config(None, set_values={f'{sec}.boxcar_search': {'n_trials': 3}})
            option = resolve_config(None, set_values={f'{sec}.boxcar_search.n_trials': 3})
            both = resolve_config(None, set_values={f'{sec}.boxcar_search.n_trials': 3,
                                                    f'{sec}.boxcar_search.enabled': True})
            off = resolve_config('wideband', set_values={f'{sec}.boxcar_search.enabled': False})
        assert whole['dedoppler']['boxcar_search'] == {'enabled': True, 'n_trials': 3}
        assert option['dedoppler']['boxcar_search'] == {'enabled': False, 'n_trials': 3}
        assert both['dedoppler']['boxcar_search'] == {'enabled': True, 'n_trials': 3}
        assert off['dedoppler']['boxcar_search'] == {'enabled': False, 'n_trials': 10}
        assert all('boxcar_search' not in c['hitsearch'] for c in (whole, option, both, off))


def test_conflicting_observation_copies_raise():
    with pytest.raises(ValueError, match="Conflicting values for 'observation.nfpc'"):
        migrate_config({'preprocess': {'dc_spike': {'nfpc': 1024}, 'blank_edges': {'nfpc': 2048}}}, warn=False)
    with pytest.raises(ValueError, match="observation.telescope"):
        migrate_config({'output': {'telescope': 'GBT'}, 'observation': {'telescope': 'Parkes'}}, warn=False)
    # Equal copies (as in a resolved schema v1 config) are fine; 'auto' copies are ignored
    cfg = migrate_config({'preprocess': {'dc_spike': {'nfpc': 1024}, 'blank_edges': {'nfpc': 1024}},
                          'output': {'telescope': 'auto'}, 'screening': {'telescope': 'GBT'}}, warn=False)
    assert cfg['observation'] == {'nfpc': 1024, 'telescope': 'GBT'}


def test_v2_shorthands():
    cfg = merge_config({'preprocess': {'flagging': {'sk': {'n_sigma': 6}}, 'normalize': {'bandpass': 'poly'},
                                       'preflag': {'edges': 0}},
                        'dedoppler': {'boxcar_search': True}, 'output': {'stamps': True}})
    assert cfg['preprocess']['flagging']['sk']['n_sigma_upper'] == 6 == cfg['preprocess']['flagging']['sk']['n_sigma_lower']
    assert cfg['preprocess']['normalize']['bandpass']['method'] == 'poly'
    assert cfg['preprocess']['preflag']['edges']['n_chan'] == 0
    assert cfg['dedoppler']['boxcar_search'] == {'enabled': True, 'n_trials': 10}
    assert cfg['output']['stamps']['enabled'] is True
    # Stamp options alone do not switch stamps on; method null switches the bandpass off
    assert merge_config({'output': {'stamps': {'padding': 8}}})['output']['stamps']['enabled'] is False
    bp = merge_config({'preprocess': {'normalize': {'bandpass': {'method': None}}}})['preprocess']['normalize']['bandpass']
    assert bp['enabled'] is False and bp['method'] == 'moving_median'
    assert merge_config({'preprocess': {'flagging': ['sk']}})['preprocess']['flagging']['method'] == ['sk']
    with warnings.catch_warnings():       # bare bools are shorthands, not legacy keys
        warnings.simplefilter('error')
        assert merge_config({'preprocess': {'normalize': False}})['preprocess']['normalize']['enabled'] is False


def test_flat_overrides_reach_v2_paths():
    from hyperseti.config import default_config
    cfg = default_config('standard', n_boxcar=4, noise_model='std', sk_flag=False, blank_edges=16,
                         n_blank=1, merge_boxcar_trials=False, rest_frame='topocentric', stamps=True)
    assert cfg['dedoppler']['boxcar_search'] == {'enabled': True, 'n_trials': 4}
    assert cfg['preprocess']['normalize']['method'] == 'std'
    assert cfg['preprocess']['flagging']['enabled'] is False
    assert cfg['preprocess']['preflag']['edges']['n_chan'] == 16
    assert cfg['hitsearch']['iterative_blanking']['enabled'] is False
    assert cfg['hitsearch']['merge_duplicates'] is False
    assert cfg['output']['rest_frame'] == 'topocentric' and cfg['output']['stamps']['enabled'] is True
    # n_boxcar=1 switches the wideband boxcar search off
    assert default_config('wideband', n_boxcar=1)['dedoppler']['boxcar_search']['enabled'] is False
    # bandpass / poly_fit: window options go to the block of the current moving method
    bp = default_config('standard', bandpass={'method': 'moving_average', 'n_points': 500})['preprocess']['normalize']['bandpass']
    assert bp['method'] == 'moving_average' and bp['moving_average']['n_points'] == 500
    bp = default_config('standard', bandpass={'n_points': 700})['preprocess']['normalize']['bandpass']
    assert bp['moving_median']['n_points'] == 700
    bp = default_config('standard', bandpass=None)['preprocess']['normalize']['bandpass']
    assert bp['enabled'] is False
    bp = default_config('standard', poly_fit=3)['preprocess']['normalize']['bandpass']
    assert bp['method'] == 'poly' and bp['poly']['order'] == 3
    bp = default_config('standard', bandpass='moving_average', poly_fit=3)['preprocess']['normalize']['bandpass']
    assert bp['method'] == 'moving_average' and bp['poly']['order'] == 3
    with pytest.raises(ValueError, match="Unknown config override 'bogus'"):
        default_config('standard', bogus=1)


def test_migrate_without_warnings():
    legacy = {'preprocess': {'noise': 'std', 'poly_fit': 2}, 'pipeline': {'n_blank': 3},
              'sk_flag': {'n_sigma': 5}, 'dedoppler': {'min_dd': None}}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        cfg = migrate_config(legacy, warn=False)
    assert cfg['preprocess']['normalize']['method'] == 'std'
    assert cfg['preprocess']['normalize']['bandpass'] == {'enabled': True, 'method': 'poly', 'poly': {'order': 2}}
    assert cfg['hitsearch']['iterative_blanking'] == {'enabled': True, 'max_iter': 3}
    assert cfg['preprocess']['flagging'] == {'enabled': True, 'sk': {'n_sigma_upper': 5, 'n_sigma_lower': 5}}
    assert cfg['dedoppler']['min_dd'] == 'auto'
    assert 'pipeline' not in cfg                                         # emptied by the moves
    assert legacy['preprocess'] == {'noise': 'std', 'poly_fit': 2}       # input untouched


def test_hit_database_migrates_stored_configs(tmp_path):
    import pandas as pd
    from hyperseti.processing.hitsearch import create_empty_hits_table
    from hyperseti.io.hit_db import HitDatabase

    v1 = {'preprocess': {'noise': 'std', 'bandpass': {'window_size': None}},
          'dedoppler': {'min_dd': None}, 'output': {'telescope': None, 'barycentric': False}}
    db_path = tmp_path / 'old.hitdb'
    with HitDatabase(db_path, mode='w') as db:
        hits = create_empty_hits_table() if callable(create_empty_hits_table) else pd.DataFrame()
        db.add_obs('obs', hits, config=v1)
    with HitDatabase(db_path, mode='r') as db, warnings.catch_warnings():
        warnings.simplefilter('error')
        stored = db.get_obs_config('obs')
    assert stored['preprocess']['normalize']['method'] == 'std' and 'noise' not in stored['preprocess']
    assert stored['preprocess']['normalize']['bandpass']['moving_median']['window_size'] == 'auto'
    assert stored['dedoppler']['min_dd'] == 'auto'
    assert stored['output'] == {'rest_frame': 'topocentric'}
    merge_config(stored)


# ---------------------------------------------------------------- --set

def test_parse_and_apply_set_values():
    vals = parse_set_values(['dedoppler.plan=optimal', 'hitsearch.threshold=12', 'screening.rules=[a, b]',
                             'dedoppler.min_dd='])
    assert vals == {'dedoppler.plan': 'optimal', 'hitsearch.threshold': 12, 'screening.rules': ['a', 'b'],
                    'dedoppler.min_dd': None}
    with pytest.raises(ValueError, match='KEY=VALUE'):
        parse_set_values(['nokey'])
    with pytest.raises(ValueError, match='KEY=VALUE'):
        parse_set_values(['=3'])
    with pytest.raises(ValueError, match='must be a mapping'):
        apply_set_values({'preprocess': {'normalize': True}}, {'preprocess.normalize.method': 'std'})


def test_resolve_config_set_values():
    cfg = resolve_config('gbt', set_values={'preprocess.flagging.sk.n_sigma_upper': 7.5}, max_dd=2.0)
    assert cfg['preprocess']['flagging']['sk']['n_sigma_upper'] == 7.5 and cfg['dedoppler']['max_dd'] == 2.0
    assert cfg['screening']['enabled'] is True                        # preset values kept
    # --set wins over the flat overrides, and legacy paths are migrated
    with pytest.warns(DeprecationWarning):
        cfg = resolve_config(None, set_values={'dedoppler.max_dd': 3.0, 'preprocess.noise': 'std'}, max_dd=2.0)
    assert cfg['dedoppler']['max_dd'] == 3.0 and cfg['preprocess']['normalize']['method'] == 'std'
    # Shorthands expand and keep the step's other options (also through a legacy key)
    for key in ('preprocess.flagging', 'preprocess.sk_flag'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            fl = resolve_config(None, set_values={key: False})['preprocess']['flagging']
        assert fl == {**DEFAULT_CONFIG['preprocess']['flagging'], 'enabled': False}
    # A legacy bandpass key set on its own goes to the default method's block
    with pytest.warns(DeprecationWarning):
        cfg = resolve_config(None, set_values={'preprocess.bandpass.n_points': 300})
    assert cfg['preprocess']['normalize']['bandpass']['moving_median']['n_points'] == 300
    with pytest.raises(ValueError, match="Unknown config key 'dedoppler.bogus'"):
        resolve_config(None, set_values={'dedoppler.bogus': 1})


# ---------------------------------------------------------------- method blocks (synthetic schema)

def _method_schema():
    """A schema with one step that selects between two algorithms."""
    return {'version': 2, 'sections': {'stage': {'description': 'A stage.', 'fields': {
        'flagging': {
            'description': 'Flag things.',
            'fields': {
                'enabled': {'type': 'bool', 'default': True, 'description': 'On.'},
                'method': {'type': ['str', 'list'], 'allowed': ['alpha', 'beta'], 'default': 'alpha',
                           'description': 'Algorithm.'},
            },
            'methods': {
                'alpha': {'description': 'A.', 'fields': {
                    'level': {'type': 'number', 'gt': 0, 'default': 3.0, 'description': 'Level.'}}},
                'beta': {'description': 'B.', 'fields': {
                    'radius': {'type': ['int', 'auto'], 'min': 1, 'default': 'auto', 'description': 'R.'},
                    'scale': {'type': 'number', 'default': 1.5, 'description': 'S.'}}},
            },
        },
    }}}}


def test_methods_validate_and_default():
    schema = _method_schema()
    defaults = schema_defaults(schema)
    assert defaults == {'stage': {'flagging': {'enabled': True, 'method': 'alpha', 'alpha': {'level': 3.0},
                                               'beta': {'radius': 'auto', 'scale': 1.5}}}}
    validate_config(defaults, schema=schema)
    good = deepcopy(defaults)
    good['stage']['flagging']['method'] = ['alpha', 'beta']
    validate_config(good, schema=schema)

    for method, match in ((['alpha', 'gamma'], 'must be one of'), ([], 'empty list'), ('gamma', 'must be one of')):
        bad = deepcopy(defaults)
        bad['stage']['flagging']['method'] = method
        with pytest.raises(ValueError, match=match):
            validate_config(bad, schema=schema)
    bad = deepcopy(defaults)
    bad['stage']['flagging']['beta']['bogus'] = 1
    with pytest.raises(ValueError, match="Unknown config key 'stage.flagging.beta.bogus'"):
        validate_config(bad, schema=schema)
    bad = deepcopy(defaults)
    bad['stage']['flagging']['alpha'] = 3
    with pytest.raises(ValueError, match='must be a mapping'):
        validate_config(bad, schema=schema)


def test_methods_render_and_warn():
    schema = _method_schema()
    defaults = schema_defaults(schema)
    text, n = render_config(defaults, Style(False), schema=schema, defaults=defaults)
    assert n == 0
    assert 'alpha:  ◂ active' in text and 'level: 3.0' in text
    assert 'beta: (inactive, 2 options)' in text and 'radius' not in text
    text, _ = render_config(defaults, Style(False), show_all=True, schema=schema, defaults=defaults)
    assert 'radius: auto' in text and 'beta:  (inactive: not used)' in text

    # A changed option in an unused block is shown (marked) and warned about
    cfg = deepcopy(defaults)
    cfg['stage']['flagging']['beta']['scale'] = 2.0
    text, n = render_config(cfg, Style(False), schema=schema, defaults=defaults)
    assert n == 1 and 'beta:  (inactive: not used)' in text and '*       scale: 2.0' in text
    assert 'radius' not in text
    msgs = config_warnings(cfg, schema=schema, defaults=defaults)
    assert msgs == ["'stage.flagging.beta' is changed but not used: 'stage.flagging.method' is 'alpha'"]
    cfg['stage']['flagging']['method'] = ['alpha', 'beta']
    assert config_warnings(cfg, schema=schema, defaults=defaults) == []

    # Changed-only shows just the change
    text, _ = render_config(cfg, Style(False), changed_only=True, schema=schema, defaults=defaults)
    assert 'level' not in text and 'scale: 2.0' in text and "method: [alpha, beta]" in text


# ---------------------------------------------------------------- no-op warnings (real schema)

def test_config_warnings():
    assert config_warnings(merge_config()) == []
    for cfg in CONFIG_PRESETS.values():
        assert config_warnings(cfg) == []

    msgs = config_warnings(merge_config({'preprocess': {'normalize': {'bandpass': {
        'moving_average': {'n_iter': 5}, 'poly': {'order': 2}}}}}))
    assert any("bandpass.moving_average' is changed but not used" in m for m in msgs)
    assert any("bandpass.poly' is changed but not used" in m for m in msgs)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        assert config_warnings(merge_config({'preprocess': {'bandpass': {'method': None, 'poly_order': 2}}})) == []

    msgs = config_warnings(merge_config({'preprocess': {'normalize': {'enabled': False, 'method': 'std'},
                                                        'flagging': {'sk': {'n_sigma_upper': 4}},
                                                        'block_sk': True}}))
    assert any("'preprocess.normalize' is disabled" in m and 'method' in m for m in msgs)
    assert any("'preprocess.flagging' is set but only used" in m for m in msgs)
    assert any('block_sk' in m and 'skipped' in m for m in msgs)

    msgs = config_warnings(merge_config({'dedoppler': {'boxcar_search': {'enabled': False, 'n_trials': 4}}}))
    assert msgs == ["'dedoppler.boxcar_search' is disabled, so 'n_trials' has no effect"]

    assert config_warnings(merge_config({'preprocess': {'normalize': {'method': 'std'}}})) == []
    assert config_warnings(merge_config({'preprocess': {'normalize': {'noise_cap': 1.5}}})) == []
    for bad_norm in (
        {'method': 'std', 'noise_cap': 1.5},
        {'noise_cap': 1.5, 'bandpass': {'method': 'poly'}},
        {'noise_cap': None, 'bandpass': {'enabled': False}},
    ):
        msgs = config_warnings(merge_config({'preprocess': {'normalize': bad_norm}}))
        assert any('noise_cap' in m for m in msgs), (bad_norm, msgs)

    msgs = config_warnings(merge_config({'screening': 'gbt_seticore2', 'dedoppler': {'kernel': 'dedoppler'}}))
    assert any('blk_sk_limit' in m for m in msgs) and not any('hit_sk_limit' in m for m in msgs)


# ---------------------------------------------------------------- hyperseti_check_config

def test_check_config_flow_and_folding():
    status, out, _ = _run([])
    assert status == 0
    flow = ' '.join(out.split('\n\n')[1].split())
    assert flow.lstrip().startswith('flow: gulps(auto) → preflag(edges 32, coarse)')
    assert 'flagging(sk) → normalize(mad, moving_median)' in flow and 'output(barycentric)' in flow
    assert 'blank_extrema' not in flow and 'screening' not in flow
    # Disabled steps show 'enabled: false' and fold their other options
    assert 'enabled: false                          # 2 more options hidden (--all)' in out
    assert 'do_neg' not in out
    status, out, _ = _run(['--all'])
    assert 'do_neg: false' in out and 'hidden' not in out

    status, out, _ = _run(['--preset', 'gbt'])
    assert 'block_sk →' in out.replace('\n        ', ' ') and 'screening(gbt_seticore2)' in out


def test_check_config_set_explain_template(tmp_path):
    status, out, _ = _run(['--set', 'preprocess.blank_extrema.do_neg=true', '-c'])
    assert status == 0 and '*     do_neg: true' in out and 'enabled: false' in out

    status, out, err = _run(['--set', 'nokey'])
    assert status == 1 and 'KEY=VALUE' in err

    status, out, _ = _run(['--preset', 'cadence', '--explain', 'dedoppler.plan'])
    assert status == 0
    assert 'default:  auto' in out and 'current:  optimal' in out and 'cadence: optimal' in out
    status, out, _ = _run(['--preset', 'cadence', '--plan', 'auto', '--explain', 'dedoppler.plan'])
    assert status == 0 and 'current:  auto' in out
    status, out, _ = _run(['--explain', 'hitsearch.iterative_blanking'])
    assert status == 0 and 'max_iter' in out and 'padding' in out
    status, _, err = _run(['--explain', 'dedoppler.nope'])
    assert status == 1 and "Unknown config key 'dedoppler.nope'" in err

    for preset in CONFIG_PRESETS:
        status, out, err = _run(['--preset', preset, '--template'])
        assert status == 0 and err == ''
        assert out.startswith('# hyperseti pipeline config')
        assert merge_config(yaml.safe_load(out)) == CONFIG_PRESETS[preset]

    status, _, err = _run(['--template', '--set', 'preprocess.normalize.bandpass.moving_average.n_iter=5'])
    assert status == 0 and 'warning:' in err and 'moving_average' in err


# ---------------------------------------------------------------- skills/schema parity

def _schema_leaf_paths(node: dict, prefix: str = '') -> list[str]:
    paths: list[str] = []
    for key, spec in (node.get('fields') or {}).items():
        full = f"{prefix}.{key}" if prefix else key
        if isinstance(spec, dict) and ('fields' in spec or 'methods' in spec):
            paths.extend(_schema_leaf_paths(spec, full))
        else:
            paths.append(full)
    for key, spec in (node.get('methods') or {}).items():
        full = f"{prefix}.{key}" if prefix else key
        paths.extend(_schema_leaf_paths(spec, full))
    return paths


def test_skill_docs_match_schemas_and_mcp():
    import ast
    from pathlib import Path
    import yaml

    repo_root = Path(__file__).resolve().parents[1]
    skill_dir = repo_root / 'skills' / 'hyperseti'
    if not skill_dir.exists():
        pytest.skip('skills/ directory not present')

    # 1. Every config_schema.yml section and leaf key appears in references/config.md
    cfg_schema = yaml.safe_load((repo_root / 'hyperseti' / 'config' / 'config_schema.yml').read_text())
    cfg_md = (skill_dir / 'references' / 'config.md').read_text()
    missing_cfg = []
    for section, node in cfg_schema['sections'].items():
        if f"## {section}" not in cfg_md:
            missing_cfg.append(f"section:{section}")
        for path in _schema_leaf_paths(node, section):
            leaf = path.split('.')[-1]
            if f"`{leaf}`" not in cfg_md and f".{leaf}`" not in cfg_md:
                missing_cfg.append(path)
    assert missing_cfg == [], f"Missing config keys in skills/hyperseti/references/config.md: {missing_cfg}"

    # 2. Every hit_db_schema.yml column appears in references/hit-table.md
    hit_schema = yaml.safe_load((repo_root / 'hyperseti' / 'io' / 'hit_db_schema.yml').read_text())
    hit_md = (skill_dir / 'references' / 'hit-table.md').read_text()
    missing_cols = []
    for col in hit_schema:
        doc_name = col.replace('bX_', 'b{X}_').replace('_cY', '_c{Y}')
        if f"`{doc_name}`" not in hit_md and f"`{col}`" not in hit_md:
            missing_cols.append(col)
    assert missing_cols == [], f"Missing hit columns in skills/hyperseti/references/hit-table.md: {missing_cols}"

    # 3. Every @_tool registered in hyperseti/mcp/ appears in skills/hyperseti/SKILL.md
    mcp_files = sorted((repo_root / 'hyperseti' / 'mcp').glob('*.py'))
    tool_names = []
    for mcp_file in mcp_files:
        tree = ast.parse(mcp_file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == '_tool':
                        name = node.name
                        for kw in dec.keywords:
                            if kw.arg == 'name' and isinstance(kw.value, ast.Constant):
                                name = kw.value.value
                        tool_names.append(name)
    assert len(tool_names) >= 20
    skill_md = (skill_dir / 'SKILL.md').read_text()
    missing_tools = [t for t in tool_names if f"`{t}`" not in skill_md]
    assert missing_tools == [], f"Missing MCP tools in skills/hyperseti/SKILL.md: {missing_tools}"


def test_yaml_safe_load_blocks_unsafe_tags(tmp_path):
    import yaml

    bad_yaml = tmp_path / "unsafe.yaml"
    bad_yaml.write_text("x: !!python/object/apply:os.system ['echo hacked']\n")
    with pytest.raises(yaml.YAMLError):
        load_config(str(bad_yaml))


def test_default_and_resolve_config(tmp_path):
    from hyperseti.config import CONFIG_PRESETS

    for name in CONFIG_PRESETS:
        cfg = default_config(name)
        assert isinstance(cfg, dict)
        assert 'preprocess' in cfg and 'dedoppler' in cfg and 'hitsearch' in cfg

    cfg = default_config('wideband', max_dd=4.5, threshold=12.0, n_blank=2, screening='gbt_seticore2')
    assert cfg['dedoppler']['max_dd'] == 4.5
    assert cfg['hitsearch']['threshold'] == 12.0
    assert cfg['hitsearch']['iterative_blanking']['enabled'] is True
    assert cfg['hitsearch']['iterative_blanking']['max_iter'] == 2
    assert cfg['dedoppler']['boxcar_search'] == {'enabled': True, 'n_trials': 10}
    assert cfg['screening'] == {
        'enabled': True, 'rules': 'gbt_seticore2', 'drop': False, 'reject_nan': True,
    }

    yaml_path = tmp_path / "custom.yaml"
    yaml_path.write_text("dedoppler:\n  max_dd: 3.0\n")
    resolved = resolve_config(str(yaml_path), threshold=18.0)
    assert resolved['dedoppler']['max_dd'] == 3.0
    assert resolved['hitsearch']['threshold'] == 18.0
    assert resolve_config(None)['dedoppler']['max_dd'] == 10.0

    with pytest.raises(ValueError, match="Unknown preset"):
        default_config("nonexistent")
    with pytest.raises(ValueError, match="Unknown config override"):
        default_config("standard", bogus_key=1)
    with pytest.raises(FileNotFoundError):
        resolve_config(str(tmp_path / "missing.yaml"))


def test_resolve_config_none_overrides():
    cfg = resolve_config('gbt', screening=None, min_dd=None, threshold=None)
    assert not cfg['screening']['enabled']
    assert cfg['screening']['rules'] is None
    assert cfg['dedoppler']['min_dd'] == 'auto'          # None resets it to 'auto'
    # None keeps the configured value for overrides with no 'off' meaning
    assert cfg['hitsearch']['threshold'] == resolve_config('gbt')['hitsearch']['threshold']
    with pytest.raises(ValueError, match='Unknown config override'):
        resolve_config(None, not_an_option=1)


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
    {'dedoppler': {'boxcar_search': 4}},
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
    assert resolve_config(None, set_values={'dedoppler.boxcar_search': {'n_trials': 3}}
                          )['dedoppler']['boxcar_search'] == {'enabled': True, 'n_trials': 3}
    assert merge_config({'dedoppler': {'boxcar_search': {'n_trials': 3}}})['dedoppler']['boxcar_search']['enabled'] is True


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
    ({'blank_hits': False, 'n_blank': 8}, (False, 16, 8)),
    ({'n_blank': 1}, (False, 1, 8)),
])
def test_legacy_blank_hits_with_n_blank(pipeline, expected):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        ib = merge_config({'pipeline': pipeline})['hitsearch']['iterative_blanking']
    assert (ib['enabled'], ib['max_iter'], ib['padding']) == expected


def test_on_off_configs():
    from hyperseti.config import on_off_configs

    kwargs = {'threshold': 30, 'set_values': {'dedoppler.max_dd': 2.0}, 'gulp_size': 1024, 'prefetch': False}
    on, off, remaining = on_off_configs(None, 8, kwargs)
    assert (on['hitsearch']['threshold'], off['hitsearch']['threshold']) == (30, 8)
    assert on['dedoppler']['max_dd'] == off['dedoppler']['max_dd'] == 2.0
    assert on['dedoppler']['plan'] == 'optimal'            # the cadence preset
    assert remaining == {'gulp_size': 1024, 'prefetch': False}
    assert set(kwargs) == {'threshold', 'set_values', 'gulp_size', 'prefetch'}
    on, off, _ = on_off_configs({'hitsearch': {'threshold': 12}}, None, {})
    assert on == off and on is not off


def test_config_overrides_and_yaml_validation(tmp_path):
    cfg = default_config('standard', n_blank=1)
    assert cfg['hitsearch']['iterative_blanking']['enabled'] is False
    assert cfg['hitsearch']['iterative_blanking']['max_iter'] == 1

    with pytest.warns(DeprecationWarning):
        merged = merge_config({'pipeline': {'n_blank': 1}})
    assert merged['hitsearch']['iterative_blanking']['enabled'] is False

    cfg_poly = default_config('standard', poly_fit=3)
    assert cfg_poly['preprocess']['normalize']['bandpass']['method'] == 'poly'
    assert cfg_poly['preprocess']['normalize']['bandpass']['poly']['order'] == 3

    cfg_scr = default_config('standard', screening=['gbt_seticore2', 'multibeam'])
    assert cfg_scr['screening'] == {
        'enabled': True, 'rules': ['gbt_seticore2', 'multibeam'], 'drop': False, 'reject_nan': True,
    }

    empty_yml = tmp_path / 'empty.yaml'
    empty_yml.write_text('')
    assert load_config(empty_yml) == {}

    list_yml = tmp_path / 'list.yaml'
    list_yml.write_text('- a\n- b\n')
    with pytest.raises(ValueError):
        load_config(list_yml)


def test_merge_config_defaults_and_overrides():
    with pytest.warns(DeprecationWarning):
        cfg = merge_config({'dedoppler': {'max_dd': 2.0}, 'preprocess': {'sk_flag': False}})
    assert cfg['dedoppler']['max_dd'] == 2.0
    assert cfg['dedoppler']['plan'] == DEFAULT_CONFIG['dedoppler']['plan']
    assert cfg['preprocess']['flagging']['enabled'] is False
    assert cfg['preprocess']['normalize']['enabled'] is True
    assert cfg['preprocess']['normalize']['bandpass']['method'] == 'moving_median'
    assert cfg['preprocess']['normalize']['method'] == 'mad'
    assert cfg['pipeline']['n_overlap'] == 'auto'
    assert cfg['pipeline']['gulp_size'] == 'auto'
    assert cfg['hitsearch']['iterative_blanking'] == {'enabled': True, 'max_iter': 16, 'padding': 8}
    with pytest.warns(DeprecationWarning):
        poly_cfg = merge_config({'preprocess': {'poly_fit': 5}})
    assert poly_cfg['preprocess']['normalize']['bandpass']['method'] == 'poly'
    assert poly_cfg['preprocess']['normalize']['bandpass']['poly']['order'] == 5
    user = {'hitsearch': {'threshold': 7}}
    merge_config(user)
    assert user == {'hitsearch': {'threshold': 7}}


def test_config_schema_completeness_and_validation():
    assert schema_defaults() == DEFAULT_CONFIG
    assert validate_config(DEFAULT_CONFIG) is DEFAULT_CONFIG

    with pytest.warns(DeprecationWarning):
        migrated = merge_config({
            'preprocess': {
                'bandpass': 'moving_average',
                'bandpass_n_points': 4096,
                'bandpass_window': 256,
                'noise': 'std',
                'blk_sk': True,
                'blank_edges': {'n_chan': 16, 'coarse_only': False},
            },
            'sk_flag': {'n_sigma': 7},
            'pipeline': {'blank_hits': {'n_blank': 3, 'padding': 12}},
        })
    bp = migrated['preprocess']['normalize']['bandpass']
    assert bp['method'] == 'moving_average'
    assert bp['moving_average']['n_points'] == 4096
    assert bp['moving_average']['window_size'] == 256
    assert migrated['preprocess']['normalize']['method'] == 'std'
    assert migrated['preprocess']['block_sk']['enabled'] is True
    assert migrated['preprocess']['preflag']['edges']['mode'] == 'gulp'
    assert migrated['preprocess']['flagging']['sk']['n_sigma_upper'] == 7
    assert migrated['preprocess']['flagging']['sk']['n_sigma_lower'] == 7
    assert migrated['hitsearch']['iterative_blanking'] == {'enabled': True, 'max_iter': 3, 'padding': 12}

    with pytest.raises(ValueError, match='Unknown config section'):
        merge_config({'bogus': {}})
    with pytest.raises(ValueError, match='Unknown config key'):
        merge_config({'dedoppler': {'unknown_opt': 1}})
    with pytest.raises(ValueError, match='must be one of'):
        merge_config({'preprocess': {'normalize': {'method': 'rms'}}})
    with pytest.raises(ValueError, match='must be >='):
        merge_config({'hitsearch': {'iterative_blanking': {'padding': -1}}})
    with pytest.raises(ValueError, match='threshold'):
        merge_config({'preprocess': {'blank_extrema': {'enabled': True}}})
    with pytest.raises(ValueError, match='min_dd'):
        merge_config({'dedoppler': {'max_dd': 1.0, 'min_dd': 2.0}})
    with pytest.raises(ValueError, match='screening.rules'):
        merge_config({'screening': {'enabled': True}})


def test_resolve_runtime_config_fills_effective_defaults():
    import numpy as np
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.pipeline import resolve_runtime_config

    def _arr(data):
        md = {'frequency_start': 1500 * u.MHz, 'time_start': Time(60000.0, format='mjd'),
              'time_step': 18.253611008 * u.s, 'frequency_step': 2.7939677238464355 * u.Hz,
              'dims': ('time', 'beam_id', 'frequency')}
        return from_metadata(np.asarray(data), md)

    da = _arr(np.zeros((16, 1, 2**18), dtype='float32'))
    cfg = merge_config({'dedoppler': {'max_dd': 2.0}, 'preprocess': {'block_sk': {'enabled': True}}})
    full = resolve_runtime_config(cfg, da, gulp_size=2**16, n_overlap=512, nfpc=2**18)

    assert cfg['dedoppler']['min_dd'] == 'auto'
    assert cfg['preprocess']['normalize']['bandpass']['moving_median']['window_size'] == 'auto'
    assert cfg['preprocess']['dc_spike']['enabled'] == 'auto'

    assert full['observation']['nfpc'] == 2**18
    assert full['preprocess']['dc_spike'] == {'enabled': True, 'n_chan': 'auto', 'padding': 2, 'n_avg': 4, 'dc_bin': 'auto'}
    assert full['preprocess']['preflag']['edges'] == {'n_chan': 32, 'mode': 'coarse'}
    bp = full['preprocess']['normalize']['bandpass']
    assert bp['method'] == 'moving_median'
    assert bp['moving_median']['window_size'] == 625
    assert bp['moving_average']['window_size'] == 'auto'
    assert full['preprocess']['normalize']['method'] == 'mad'
    assert full['preprocess']['block_sk'] == {'enabled': True, 'n_chan_subband': 8192, 'n_dilate': 3, 'z_det': 5.0}
    assert full['preprocess']['flagging'] == DEFAULT_CONFIG['preprocess']['flagging']
    assert full['dedoppler']['min_dd'] == -2.0
    assert isinstance(full['hitsearch']['min_fdistance'], int) and full['hitsearch']['min_fdistance'] > 0
    assert full['pipeline']['gulp_size'] == 2**16
    assert full['pipeline']['n_overlap'] == 512
    assert full['hitsearch']['iterative_blanking'] == {'enabled': True, 'max_iter': 16, 'padding': 8}

    validate_config(full)
    dumped = yaml.safe_dump(full, sort_keys=False)
    reloaded = yaml.safe_load(dumped)
    assert reloaded == full
    assert merge_config(reloaded) == full

    full_ns = resolve_runtime_config(cfg, da, gulp_size=2**16, n_overlap=0, nfpc=None)
    assert full_ns['preprocess']['dc_spike']['enabled'] is False
    assert full_ns['observation']['nfpc'] == 'auto'
    da1 = _arr(np.zeros((1, 1, 2**12), dtype='float32'))
    full_1 = resolve_runtime_config(cfg, da1, gulp_size=2**12, n_overlap=0, nfpc=None)
    assert full_1['preprocess']['flagging']['enabled'] is False

