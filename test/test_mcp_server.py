"""Tests for the MCP server (hyperseti.mcp_server), called through an in-process MCP client."""
from __future__ import annotations

import base64
import json
import os

import h5py
import numpy as np
import pytest

pytest.importorskip('mcp')

import anyio  # noqa: E402  (installed with mcp)
from mcp import Client  # noqa: E402

from hyperseti.gpu import HAS_CUPY  # noqa: E402
from hyperseti.mcp_server import _check_output, mcp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
VOYAGER_CSV = os.path.join(HERE, '..', 'hyperseti', 'test_data', 'Voyager1_59046_80036.csv')


def call(tool: str, **args):
    """Call a tool and return the CallToolResult."""
    async def _run():
        async with Client(mcp) as client:
            return await client.call_tool(tool, args)
    return anyio.run(_run)


def ok(tool: str, **args) -> dict:
    """Call a tool that must succeed and return its structured result."""
    res = call(tool, **args)
    assert not res.is_error, res.content[0].text
    if res.structured_content is not None:
        return res.structured_content
    return json.loads(res.content[0].text)


@pytest.fixture
def small_h5(tmp_path):
    """A small filterbank-style .h5 file: 8 time steps, 1 beam, 4096 channels."""
    path = tmp_path / 'small.h5'
    rng = np.random.default_rng(1)
    with h5py.File(path, 'w') as h5:
        d = h5.create_dataset('data', data=rng.normal(10, 1, (8, 1, 4096)).astype('float32'))
        d.attrs.update({'tstart': 60000.0, 'tsamp': 18.0, 'fch1': 1500.0, 'foff': -2.8e-6,
                        'source_name': 'TEST', 'telescope_id': 6})
    return path


def test_tools_listed():
    async def _run():
        async with Client(mcp) as client:
            return {t.name: t for t in (await client.list_tools()).tools}
    tools = anyio.run(_run)
    expected = {
        'hyperseti_status', 'list_files', 'inspect_file', 'get_config', 'explain_config',
        'run_search', 'run_batch_search', 'read_hits', 'query_database', 'list_observations',
        'inspect_observation', 'manage_database', 'screen_hits', 'classify_hits', 'plot_hit',
        'plot_spectrum', 'plot_event', 'plot_summary', 'convert_hits', 'search_cadence',
        'find_cadence_events',
    }
    assert set(tools) == expected
    assert tools['read_hits'].annotations.read_only_hint
    assert not tools['run_search'].annotations.read_only_hint
    assert tools['manage_database'].annotations.destructive_hint
    # Context parameter must not leak into tool input schemas
    assert 'ctx' not in tools['run_search'].input_schema['properties']
    assert 'ctx' not in tools['search_cadence'].input_schema['properties']
    assert 'ctx' not in tools['run_batch_search'].input_schema['properties']


def test_status():
    res = ok('hyperseti_status')
    assert 'standard' in res['presets']
    assert 'gbt_seticore2' in res['screening_rules']
    assert 'gbt_known_rfi' in res['preflag_files']
    assert 'satellites' in res['carrier_catalogs']
    assert 'spacecraft' in res['carrier_catalogs']
    assert 'CW_TONE' in res['signal_classes']
    assert {'sk', 'iqrm', 'sumthreshold'}.issubset(set(res['flagging_methods']))
    assert {'barycentric', 'lsrk', 'topocentric'}.issubset(set(res['rest_frames']))
    assert res['gpu_search_available'] in (True, False)


def test_list_files(tmp_path, small_h5):
    from hyperseti.io import HitDatabase
    db = tmp_path / 'obs.hitdb'
    HitDatabase(db, mode='a').close()
    (tmp_path / 'hits.csv').write_text('a,b\n1,2\n')
    (tmp_path / 'cfg.yaml').write_text('dedoppler:\n  max_dd: 4.0\n')
    (tmp_path / 'ignore.txt').write_text('hi\n')

    res = ok('list_files', directory=str(tmp_path))
    by_name = {f['name']: f['kind'] for f in res['files']}
    assert by_name == {
        'small.h5': 'data',
        'obs.hitdb': 'hitdb',
        'hits.csv': 'hits',
        'cfg.yaml': 'config',
    }
    filtered = ok('list_files', directory=str(tmp_path), pattern='*.h5')
    assert [f['name'] for f in filtered['files']] == ['small.h5']


def test_get_config_valid_and_invalid():
    res = ok('get_config', preset='gbt', overrides={'max_dd': 4.0})
    assert res['valid']
    assert 'max_dd: 4.0' in res['config_yaml'] and 'gbt_seticore2' in res['config_yaml']
    assert isinstance(res['flow'], list) and len(res['flow']) >= 1
    assert res['warnings'] == []

    tmpl = ok('get_config', preset='standard', template=True)
    assert tmpl['valid'] and '# ' in tmpl['config_yaml'] and 'comb_blanking' in tmpl['config_yaml']

    bad = ok('get_config', overrides={'max_dd': 1.0, 'min_dd': 3.0})
    assert not bad['valid'] and 'min_dd' in bad['errors']

    # Unknown preset returns valid=False consistently (not ToolError)
    bad_preset = ok('get_config', preset='bogus_preset')
    assert not bad_preset['valid'] and 'bogus_preset' in bad_preset['errors']

    # Any option by dotted key, with warnings for settings that do nothing
    res = ok('get_config', set_values={'dedoppler.plan': 'optimal',
                                       'preprocess.normalize.bandpass.moving_average.n_iter': 5})
    assert res['valid'] and 'plan: optimal' in res['config_yaml']
    assert any('moving_average' in w for w in res['warnings'])
    bad = ok('get_config', set_values={'dedoppler.bogus': 1})
    assert not bad['valid'] and 'dedoppler.bogus' in bad['errors']


def test_explain_config():
    leaf = ok('explain_config', key='dedoppler.plan', preset='cadence')
    assert not leaf['is_section']
    assert 'optimal' in leaf['text']
    assert 'stepped' in leaf['allowed']

    sec = ok('explain_config', key='preprocess.flagging')
    assert sec['is_section']
    assert 'sk' in sec['methods']

    bad = call('explain_config', key='dedoppler.not_a_key')
    assert bad.is_error


def test_inspect_file(small_h5):
    res = ok('inspect_file', path=str(small_h5), max_dd=4.0)
    assert (res['n_time'], res['n_beam'], res['n_chan']) == (8, 1, 4096)
    assert res['source'] == 'TEST'
    assert res['telescope_name'] == 'GBT'
    assert res['file_size_mb'] >= 0
    assert res['recommended_gulp_size'] == 4096
    assert res['dedoppler_mem_estimate_mb'] > 0
    assert res['channel_width_hz'] == pytest.approx(-2.8)
    assert res['drift_resolution_hz_s'] == pytest.approx(2.8 / (18.0 * 7))


def test_inspect_file_infers_nfpc_voyager():
    from hyperseti.test_data import voyager_h5
    res = ok('inspect_file', path=voyager_h5)
    assert res['nfpc'] == 1048576
    assert res['n_coarse_channels'] == 1
    assert res['nfpc_source'] == 'HSR-Rev2A'
    assert res['telescope_name'] == 'GBT'


def test_read_hits_query_sort_limit_pagination_summary():
    res = ok('read_hits', hits_path=VOYAGER_CSV, query='snr < 500', sort_by='f_start',
             ascending=True, limit=1, columns=['hit_index', 'f_start', 'snr'])
    assert res['n_total'] == 3 and res['n_selected'] == 2
    assert res['has_more'] is True and res['offset'] == 0
    assert 'columns_available' not in res   # omitted when explicit columns given
    assert len(res['hits']) == 1 and set(res['hits'][0]) == {'hit_index', 'f_start', 'snr'}
    assert res['hits'][0]['hit_index'] in (1, 2)

    # Page 2 via offset
    page2 = ok('read_hits', hits_path=VOYAGER_CSV, query='snr < 500', sort_by='f_start',
               ascending=True, offset=1, limit=1, columns=['hit_index', 'f_start', 'snr'])
    assert page2['has_more'] is False and len(page2['hits']) == 1
    assert page2['hits'][0]['hit_index'] != res['hits'][0]['hit_index']

    # Invalid column raises ToolError instead of silently dumping all columns
    bad_col = call('read_hits', hits_path=VOYAGER_CSV, columns=['bogus_col'])
    assert bad_col.is_error and 'bogus_col' in bad_col.content[0].text

    # Summary-only mode
    summ = ok('read_hits', hits_path=VOYAGER_CSV, summary_only=True)
    assert 'hits' not in summ
    assert summ['summary']['n_hits'] == 3
    assert summ['summary']['snr']['max'] > 900
    assert 'zero_drift_hits' in summ['summary']


def test_screen_hits_flags_and_save(tmp_path):
    strict = tmp_path / 'strict.yaml'
    strict.write_text('name: strict\ndefaults:\n  hit_sk_limit: 1.5\n')
    out_csv = tmp_path / 'screened.csv'
    res = ok('screen_hits', hits_path=VOYAGER_CSV, rules=str(strict),
             include_failing=True, output_path=str(out_csv))
    assert res['n_hits'] == 3 and res['n_pass'] < 3
    n_fail = res['n_hits'] - res['n_pass']
    assert res['n_failing_by_rule']['hit_sk'] == n_fail
    assert len(res['failing_hits']) == n_fail
    assert 'hit_sk' in res['failing_hits'][0]['screen_flag_names']
    assert out_csv.exists()

    # Save screened hits into a .hitdb database
    out_db = tmp_path / 'screened.hitdb'
    res_db = ok('screen_hits', hits_path=VOYAGER_CSV, rules=str(strict),
                output_path=str(out_db))
    assert out_db.is_dir() and res_db['output_path'] == str(out_db)
    obs = ok('list_observations', db_path=str(out_db))
    assert len(obs['observations']) == 1 and obs['observations'][0]['n_hits'] == 3


def test_classify_hits_and_save(tmp_path):
    out_csv = tmp_path / 'classified.csv'
    res = ok('classify_hits', hits_path=VOYAGER_CSV, catalogs=['satellites', 'spacecraft'],
             output_path=str(out_csv))
    assert res['n_hits'] == 3
    assert res['n_components'] >= 1
    assert 'signal_classes' in res and sum(res['signal_classes'].values()) == 3
    assert 'VOYAGER_1_XBAND' in res['rfi_sources']
    assert 'SPACECRAFT' in res['rfi_categories']
    assert res['hits'][0]['rfi_source'] == 'VOYAGER_1_XBAND'
    assert out_csv.exists()

    # Read classified CSV back with summary_only=True to verify Stage 2 summary stats
    summ = ok('read_hits', hits_path=str(out_csv), summary_only=True)
    assert summ['summary']['n_components'] == res['n_components']
    assert summ['summary']['rfi_sources']['VOYAGER_1_XBAND'] >= 1

    # Save to .hitdb and verify it can be read back
    out_db = tmp_path / 'classified.hitdb'
    ok('classify_hits', hits_path=VOYAGER_CSV, catalogs=None, output_path=str(out_db))
    assert out_db.is_dir()
    read_back = ok('read_hits', hits_path=str(out_db))
    assert read_back['n_total'] == 3 and 'signal_class' in read_back['hits'][0]


def test_allowed_roots(tmp_path, monkeypatch):
    monkeypatch.setenv('HYPERSETI_MCP_ROOTS', str(tmp_path))
    res = call('read_hits', hits_path=VOYAGER_CSV)
    assert res.is_error and 'HYPERSETI_MCP_ROOTS' in res.content[0].text
    # list_files without directory defaults to HYPERSETI_MCP_ROOTS
    lf = ok('list_files')
    assert lf['searched'] == [str(tmp_path.resolve())]


def test_output_not_overwritten(tmp_path):
    existing = tmp_path / 'hits.csv'
    existing.write_text('x\n')
    with pytest.raises(FileExistsError):
        _check_output(str(existing), overwrite=False)
    assert _check_output(str(existing), overwrite=True) == existing
    from hyperseti.io import HitDatabase
    db = tmp_path / 'hits.hitdb'      # hit databases are appended to, so they are allowed
    HitDatabase(db, mode='a').close()
    assert _check_output(str(db), overwrite=False) == db
    # ... but not an existing file or directory that is not a hit database
    junk = tmp_path / 'junk.hitdb'
    junk.write_bytes(b'')
    with pytest.raises(FileExistsError, match='not a hyperseti hit database'):
        _check_output(str(junk), overwrite=True)


def test_resources_and_prompts():
    async def _run():
        async with Client(mcp) as client:
            schema = await client.read_resource('hyperseti://config/schema')
            preset = await client.read_resource('hyperseti://config/preset/cadence')
            rules_list = await client.read_resource('hyperseti://screening/rules')
            rule = await client.read_resource('hyperseti://screening/rules/gbt_seticore2')
            flags_list = await client.read_resource('hyperseti://preflag/files')
            flag = await client.read_resource('hyperseti://preflag/files/gbt_known_rfi')
            cats_list = await client.read_resource('hyperseti://catalogs')
            sat_cat = await client.read_resource('hyperseti://catalogs/satellites')
            spc_cat = await client.read_resource('hyperseti://catalogs/spacecraft')
            prompts = (await client.list_prompts()).prompts
            p_res = await client.get_prompt('search_single_file', {'path': '/data/obs.h5'})
            return (schema.contents[0].text, preset.contents[0].text,
                    rules_list.contents[0].text, rule.contents[0].text,
                    flags_list.contents[0].text, flag.contents[0].text,
                    cats_list.contents[0].text, sat_cat.contents[0].text, spc_cat.contents[0].text,
                    [p.name for p in prompts], p_res.messages[0].content.text)

    (schema, preset, rules_list, rule, flags_list, flag,
     cats_list, sat_cat, spc_cat, prompt_names, prompt_text) = anyio.run(_run)
    assert 'dedoppler' in schema
    assert 'plan: optimal' in preset
    assert 'gbt_seticore2' in rules_list and 'hit_sk_limit' in rule
    assert 'gbt_known_rfi' in flags_list and 'ranges' in flag
    assert 'satellites' in cats_list and 'CW_TONE' in cats_list
    assert 'sources:' in sat_cat and 'VOYAGER_1_XBAND' in spc_cat
    assert set(prompt_names) == {'search_single_file', 'search_cadence', 'triage_hits'}
    assert '/data/obs.h5' in prompt_text


def test_plot_hit_and_summary_voyager(tmp_path):
    from hyperseti.test_data import voyager_h5
    res = call('plot_hit', data_path=voyager_h5, hits_path=VOYAGER_CSV, hit_index=0, plot='waterfall')
    assert not res.is_error, res.content[0].text
    assert base64.b64decode(res.content[0].data)[:8] == b'\x89PNG\r\n\x1a\n'

    # Target by frequency and save to disk
    png_out = tmp_path / 'hit.png'
    saved = ok('plot_hit', data_path=voyager_h5, hits_path=VOYAGER_CSV,
               f_start_mhz=8419.5427, plot='waterfall', dpi=72, save_path=str(png_out))
    assert png_out.exists() and saved['bytes'] > 1000
    assert saved['hit_index'] == 0 and saved['f_start'] == pytest.approx(8419.5427, abs=1e-3)

    # Spectrum plot (sub-band + hit overlay)
    spec_png = tmp_path / 'spectrum.png'
    spec_saved = ok('plot_spectrum', data_path=voyager_h5, f_min_mhz=8419.50, f_max_mhz=8419.60,
                    hits_path=VOYAGER_CSV, dpi=72, save_path=str(spec_png))
    assert spec_png.exists() and spec_saved['bytes'] > 1000

    # Summary plot
    summ_png = tmp_path / 'summary.png'
    ok('plot_summary', hits_path=VOYAGER_CSV, kind='hits', save_path=str(summ_png))
    assert summ_png.exists()

    bad = call('plot_hit', data_path=voyager_h5, hits_path=VOYAGER_CSV, hit_index=99)
    assert bad.is_error and 'out of range' in bad.content[0].text


def test_database_tools_cpu(tmp_path):
    import pandas as pd
    from hyperseti.io import HitDatabase
    db_path = tmp_path / 'multi.hitdb'
    df = pd.read_csv(VOYAGER_CSV)
    with HitDatabase(str(db_path), mode='a') as db:
        db.add_obs('obs_a', df, config={'dedoppler': {'max_dd': 4.0}})
        db.add_obs('obs_b', df.iloc[:1].copy(), config={'dedoppler': {'max_dd': 2.0}})

    # Multi-obs read_hits error uses MCP parameter name (obs_id), not --obs-id
    err = call('read_hits', hits_path=str(db_path))
    assert err.is_error and 'obs_id' in err.content[0].text and '--obs-id' not in err.content[0].text

    # query_database across all observations
    q = ok('query_database', db_path=str(db_path), query='snr > 100')
    assert q['n_selected'] >= 2
    assert 'obs_id' in q['hits'][0]

    qs = ok('query_database', db_path=str(db_path), summary_only=True)
    assert qs['summary']['hits_by_obs'] == {'obs_a': 3, 'obs_b': 1}

    # inspect_observation
    obs_info = ok('inspect_observation', db_path=str(db_path), obs_id='obs_a')
    assert obs_info['n_hits'] == 3 and 'max_dd: 4.0' in obs_info['config_yaml']

    # manage_database: convert parquet -> hdf5, then remove_obs
    h5_out = tmp_path / 'converted.h5'
    conv = ok('manage_database', db_path=str(db_path), action='convert',
              output_path=str(h5_out), format='hdf5')
    assert conv['n_observations'] == 2 and h5_out.is_file()

    rem = ok('manage_database', db_path=str(db_path), action='remove_obs', obs_id='obs_b')
    assert rem['remaining_observations'] == ['obs_a']


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_run_search_and_batch_voyager(tmp_path):
    from hyperseti.test_data import voyager_h5
    out = tmp_path / 'voyager.hitdb'
    res = ok('run_search', path=voyager_h5, overrides={'max_dd': 4.0}, output_path=str(out), max_hits=1)
    assert res['n_hits'] >= 1 and len(res['hits']) == 1
    assert res['hits'][0]['channel_idx'] == 659989          # Voyager carrier
    assert out.exists()
    listing = ok('list_observations', db_path=str(out))
    assert listing['format'] == 'parquet' and out.is_dir()
    obs = listing['observations']
    assert obs[0]['n_hits'] == res['n_hits']
    dat = ok('convert_hits', hits_path=str(out), to='dat',
             output_path=str(tmp_path / 'voyager.dat'))
    assert os.path.exists(dat['output_path'])

    # plot_hit auto-resolves data_path from the .hitdb observation metadata
    auto_png = tmp_path / 'auto_hit.png'
    auto_plot = ok('plot_hit', hits_path=str(out), hit_index=0, plot='waterfall',
                   dpi=72, save_path=str(auto_png))
    assert auto_png.exists() and auto_plot['hit_index'] == 0

    # Batch search
    batch_db = tmp_path / 'batch.hitdb'
    batch = ok('run_batch_search', paths=[voyager_h5], overrides={'max_dd': 4.0},
               output_path=str(batch_db))
    assert batch['n_succeeded'] == 1 and batch['n_failed'] == 0
    assert batch_db.exists()


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_cadence_search_cpu_events_and_plot_event(tmp_path):
    from hyperseti.test_data import voyager_h5
    voy_dir = os.path.dirname(voyager_h5)
    voy_files = sorted(os.path.join(voy_dir, f) for f in os.listdir(voy_dir) if f.endswith('.h5'))
    if len(voy_files) < 6:
        pytest.skip('needs full 6-scan Voyager cadence')

    db_out = tmp_path / 'cadence.hitdb'
    ev_out = tmp_path / 'events.csv'
    res = ok('search_cadence', paths=voy_files, preset='gbt', pattern='ABACAD',
             overrides={'max_dd': 4.0}, db_out=str(db_out), events_out=str(ev_out))
    assert res['n_events'] >= 1 and ev_out.exists()

    # Re-running with overwrite=False must refuse to overwrite existing observations
    dup = call('search_cadence', paths=voy_files, preset='gbt', pattern='ABACAD',
               overrides={'max_dd': 4.0}, db_out=str(db_out), overwrite=False)
    assert dup.is_error

    # CPU-only find_cadence_events on existing db_out
    ev_cpu = tmp_path / 'events_cpu.csv'
    cpu_res = ok('find_cadence_events', data_paths=voy_files, db_path=str(db_out),
                 pattern='ABACAD', method='seticore', events_out=str(ev_cpu))
    assert cpu_res['n_events'] == res['n_events'] and ev_cpu.exists()

    # plot_event on the saved events CSV
    ev_png = tmp_path / 'event0.png'
    p_res = ok('plot_event', events_path=str(ev_cpu), data_paths=voy_files,
               pattern='ABACAD', event_id=0, dpi=72, save_path=str(ev_png))
    assert ev_png.exists() and p_res['bytes'] > 1000


def test_search_needs_gpu(monkeypatch, small_h5):
    monkeypatch.setattr('hyperseti.HAS_CUPY', False)
    res = call('run_search', path=str(small_h5))
    assert res.is_error and 'GPU' in res.content[0].text
    res_b = call('run_batch_search', paths=[str(small_h5)])
    assert res_b.is_error and 'GPU' in res_b.content[0].text
