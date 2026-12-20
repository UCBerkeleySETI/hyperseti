"""Tests for config schema v2 machinery: 'auto' values, migrations, method blocks, --set,
no-op warnings, and the hyperseti_check_config display (flow, folding, --explain, --template)."""
import io
import warnings
from copy import deepcopy

import pytest
import yaml

from hyperseti.check_config import Style, build_parser, check, render_config
from hyperseti.config import (CONFIG_PRESETS, DEFAULT_CONFIG, LEGACY_MOVES, apply_set_values, config_warnings,
                              is_auto, load_config_schema, merge_config, migrate_config, none_if_auto,
                              parse_set_values, resolve_config, schema_defaults, schema_node, validate_config)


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
    for key, child in spec.get('fields', {}).items():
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
    expected = {'preprocess.dc_spike.nfpc', 'preprocess.dc_spike.dc_bin', 'preprocess.dc_spike.enabled',
                'preprocess.bandpass.window_size', 'preprocess.blank_edges.nfpc', 'dedoppler.min_dd',
                'hitsearch.min_fdistance', 'pipeline.gulp_size', 'pipeline.n_overlap',
                'screening.telescope', 'output.telescope'}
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


@pytest.mark.parametrize('move', LEGACY_MOVES, ids=lambda m: m.old)
def test_every_legacy_move_migrates_with_a_warning(move):
    new_default = DEFAULT_CONFIG
    for part in move.new.split('.'):
        new_default = new_default[part]
    # A value of the right type for the new key, given at the old path
    old_val = {'preprocess.blank_edges.coarse_only': False, 'preprocess.blk_sk': True}.get(move.old, new_default)
    if move.old == 'preprocess.blank_edges.coarse_only':
        raw = {'preprocess': {'blank_edges': {'n_chan': 16, 'coarse_only': old_val}}}
    else:
        raw = apply_set_values({}, {move.old: old_val})
    with pytest.warns(DeprecationWarning, match=move.old.split('.')[-1]):
        cfg = merge_config(raw)
    node = cfg
    for part in move.new.split('.'):
        node = node[part]
    expected = move.transform(old_val) if move.transform else old_val
    if move.old == 'preprocess.blk_sk':
        assert node['enabled'] is True
    else:
        assert node == expected


def test_new_key_wins_over_legacy_key():
    with pytest.warns(DeprecationWarning):
        cfg = merge_config({'preprocess': {'noise': 'std', 'noise_model': 'mad'}})
    assert cfg['preprocess']['noise_model'] == 'mad'


def test_migrate_without_warnings():
    legacy = {'preprocess': {'noise': 'std', 'poly_fit': 2}, 'pipeline': {'n_blank': 3},
              'sk_flag': {'n_sigma': 5}, 'dedoppler': {'min_dd': None}}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        cfg = migrate_config(legacy, warn=False)
    assert cfg['preprocess']['noise_model'] == 'std'
    assert cfg['preprocess']['bandpass'] == {'poly_order': 2, 'method': 'poly'}
    assert cfg['pipeline']['iterative_blanking'] == {'enabled': True, 'max_iter': 3}
    assert cfg['preprocess']['sk_flag'] == {'n_sigma': 5, 'enabled': True}
    assert cfg['dedoppler']['min_dd'] == 'auto'
    assert legacy['preprocess'] == {'noise': 'std', 'poly_fit': 2}       # input untouched


def test_hit_database_migrates_stored_configs(tmp_path):
    import pandas as pd
    from hyperseti.hits import create_empty_hits_table
    from hyperseti.io.hit_db import HitDatabase

    v1 = {'preprocess': {'noise': 'std', 'bandpass': {'window_size': None}},
          'dedoppler': {'min_dd': None}, 'output': {'telescope': None}}
    db_path = tmp_path / 'old.hitdb'
    with HitDatabase(db_path, mode='w') as db:
        hits = create_empty_hits_table() if callable(create_empty_hits_table) else pd.DataFrame()
        db.add_obs('obs', hits, config=v1)
    with HitDatabase(db_path, mode='r') as db, warnings.catch_warnings():
        warnings.simplefilter('error')
        stored = db.get_obs_config('obs')
    assert stored['preprocess']['noise_model'] == 'std' and 'noise' not in stored['preprocess']
    assert stored['preprocess']['bandpass']['window_size'] == 'auto'
    assert stored['dedoppler']['min_dd'] == 'auto'
    assert stored['output']['telescope'] == 'auto'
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
        apply_set_values({'preprocess': {'sk_flag': True}}, {'preprocess.sk_flag.n_sigma': 3})


def test_resolve_config_set_values():
    cfg = resolve_config('gbt', set_values={'preprocess.sk_flag.n_sigma_upper': 7.5}, max_dd=2.0)
    assert cfg['preprocess']['sk_flag']['n_sigma_upper'] == 7.5 and cfg['dedoppler']['max_dd'] == 2.0
    assert cfg['screening']['enabled'] is True                        # preset values kept
    # --set wins over the flat overrides, and legacy paths are migrated
    with pytest.warns(DeprecationWarning):
        cfg = resolve_config(None, set_values={'dedoppler.max_dd': 3.0, 'preprocess.noise': 'std'}, max_dd=2.0)
    assert cfg['dedoppler']['max_dd'] == 3.0 and cfg['preprocess']['noise_model'] == 'std'
    # Shorthands expand and keep the step's other options
    sk = resolve_config(None, set_values={'preprocess.sk_flag': False})['preprocess']['sk_flag']
    assert sk == {**DEFAULT_CONFIG['preprocess']['sk_flag'], 'enabled': False}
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

    msgs = config_warnings(merge_config({'preprocess': {'bandpass': {'n_iter': 5, 'poly_order': 2}}}))
    assert any("bandpass.n_iter' is changed but not used" in m for m in msgs)
    assert any("bandpass.poly_order' is changed but not used" in m for m in msgs)
    assert config_warnings(merge_config({'preprocess': {'bandpass': {'method': None, 'poly_order': 2}}})) == []

    msgs = config_warnings(merge_config({'preprocess': {'normalize': False, 'noise_model': 'std',
                                                        'block_sk': True}}))
    assert any('noise_model' in m and 'normalize' in m for m in msgs)
    assert any('block_sk' in m and 'skipped' in m for m in msgs)

    msgs = config_warnings(merge_config({'screening': 'gbt_seticore2', 'dedoppler': {'kernel': 'dedoppler'}}))
    assert any('blk_sk_limit' in m for m in msgs) and any('hit_sk_limit' in m for m in msgs)

    msgs = config_warnings(merge_config({'preprocess': {'blank_edges': {'mode': 'gulp', 'nfpc': 1024}}}))
    assert msgs == ["'preprocess.blank_edges.nfpc' is not used when 'mode' is 'gulp'"]


# ---------------------------------------------------------------- hyperseti_check_config

def test_check_config_flow_and_folding():
    status, out, _ = _run([])
    assert status == 0
    flow = out.split('\n\n')[1]
    assert flow.lstrip().startswith('flow: gulps(auto)') and 'normalize(mad, moving_median)' in flow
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
    assert 'default:  stepped' in out and 'current:  optimal' in out and 'cadence: optimal' in out
    status, out, _ = _run(['--explain', 'pipeline.iterative_blanking'])
    assert status == 0 and 'max_iter' in out and 'padding' in out
    status, _, err = _run(['--explain', 'dedoppler.nope'])
    assert status == 1 and "Unknown config key 'dedoppler.nope'" in err

    for preset in CONFIG_PRESETS:
        status, out, err = _run(['--preset', preset, '--template'])
        assert status == 0 and err == ''
        assert out.startswith('# hyperseti pipeline config')
        assert merge_config(yaml.safe_load(out)) == CONFIG_PRESETS[preset]

    status, _, err = _run(['--template', '--set', 'preprocess.bandpass.n_iter=5'])
    assert status == 0 and 'warning:' in err and 'n_iter' in err
