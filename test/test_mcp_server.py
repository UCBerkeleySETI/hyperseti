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

from hyperseti.utils.gpu import HAS_CUPY  # noqa: E402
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
    assert abs(res['hits'][0]['channel_idx'] - 659989) <= 1     # Voyager carrier (jetsum can be one channel below ddsk)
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
    assert cpu_res['n_rejected_by_data_check'] == 0

    # The track method also checks Voyager's carrier against the OFF scans' data
    trk_res = ok('find_cadence_events', data_paths=voy_files, db_path=str(db_out), pattern='ABACAD', method='track')
    assert trk_res['n_events'] == 1 and trk_res['n_rejected_by_data_check'] == 0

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


# ---------------------------------------------------------------- paths, queries and outputs

@pytest.fixture
def rooted(tmp_path, monkeypatch):
    """Directories (inside, outside) of HYPERSETI_MCP_ROOTS, with a hit table inside."""
    root, outside = tmp_path / 'root', tmp_path / 'outside'
    root.mkdir()
    outside.mkdir()
    (root / 'hits.csv').write_text(open(VOYAGER_CSV).read())
    monkeypatch.setenv('HYPERSETI_MCP_ROOTS', str(root))
    return root, outside


def tone_h5(path, seed=1, tone=True):
    """A small file (16 time steps, 32768 channels), with a drifting tone if ``tone``."""
    data = np.random.default_rng(seed).normal(100, 5, (16, 1, 2**15)).astype('float32')
    if tone:
        data[np.arange(16), 0, 5000 + np.arange(16)] += 100
    with h5py.File(path, 'w') as h5:
        d = h5.create_dataset('data', data=data)
        d.attrs.update({'tstart': 60000.0, 'tsamp': 18.25, 'fch1': 1500.0, 'foff': -2.7939677e-6,
                        'source_name': 'TEST', 'telescope_id': 6})
    return str(path)


SEARCH = {'max_dd': 1.0, 'threshold': 15}


@pytest.mark.parametrize('query', [
    "@os.system('touch {marker}') == 0",
    "@hits.to_csv('{marker}') == None",
    "@df.to_csv('{marker}') == None",
    "snr.to_csv('{marker}') == None",
    "snr.__class__ == 1",
    "__import__('os').system('touch {marker}') == 0",
    "rfi == '`' or @os.system('touch {marker}') == 0 or rfi == '`'",
    "snr > '''\n@os.system('touch {marker}')\n'''",
    "snr[0] > 1",
    "",
    "snr",
    "snr >",
])
def test_queries_cannot_run_code(tmp_path, query):
    from hyperseti.io import HitDatabase
    import pandas as pd
    db_path, marker = tmp_path / 'hits.hitdb', tmp_path / 'marker'
    with HitDatabase(db_path, mode='a') as db:
        db.add_obs('x', pd.read_csv(VOYAGER_CSV))
    query = query.replace('{marker}', str(marker))
    calls = [call('query_database', db_path=str(db_path), query=query),
             call('read_hits', hits_path=VOYAGER_CSV, query=query)]
    assert not marker.exists()
    if query:       # an empty query means no query
        assert all(res.is_error and 'query' in res.content[0].text for res in calls)


@pytest.mark.parametrize('query', [
    '9**99999999 > snr', '9**9**9 > snr', '((9**32)**32)**32 > snr', "'a' * 10 == 'b'", '[1] * 10 == snr',
])
def test_queries_cannot_exhaust_the_server(query):
    """Constant arithmetic has no size limit in Python, so these could hang the server."""
    res = call('read_hits', hits_path=VOYAGER_CSV, query=query)
    assert res.is_error and 'query' in res.content[0].text


@pytest.mark.parametrize('query', ['10**(snr / 1000) > 1', 'snr**2 > 10**3', 'snr**-1 < 1'])
def test_queries_allow_powers(query):
    assert ok('read_hits', hits_path=VOYAGER_CSV, query=query)['hits']


@pytest.mark.parametrize('query, n_expected', [
    ('snr > 229 and abs(drift_rate) > 0.05', None),
    ('(snr > 229) & ~(beam_idx == 1)', None),
    ('f_start * 2 - 1 > 16000 or snr ** 2 < 0', 3),
    ('channel_idx in [659989, 5]', 1),
    ('channel_idx not in (659989, 5)', 2),
    ('not snr < 0', 3),
    ('8419.5 < f_start < 8419.55', None),
    ('`odd name` == "a@b `c`"', 1),
])
def test_queries_supported(tmp_path, query, n_expected):
    import pandas as pd
    hits = pd.read_csv(VOYAGER_CSV)
    hits['odd name'] = ['a@b `c`', 'x', 'y']
    path = tmp_path / 'hits.csv'
    hits.to_csv(path, index=False)
    if n_expected is None:
        n_expected = len(hits.query(query))
    res = ok('read_hits', hits_path=str(path), query=query)
    assert res['n_selected'] == n_expected
    assert all('quoted_column' not in c for c in res['columns_available'])


def test_roots_cover_every_path_option(rooted):
    root, outside = rooted
    (outside / 'cfg.yaml').write_text('dedoppler: {max_dd: 3.0}\n')
    (outside / 'rules.txt').write_text('name: x\nregions: []\n')
    (outside / 'flags.yaml').write_text('ranges: []\n')
    (root / 'link.yaml').symlink_to(outside / 'cfg.yaml')
    (root / 'cfg.yaml').write_text(f'preprocess: {{preflag: {{file: {outside}/flags.yaml}}}}\n')
    refused = [
        call('get_config', config_path=str(root / 'link.yaml')),
        call('get_config', config_path=str(root / 'cfg.yaml')),
        call('get_config', set_values={'preprocess.preflag.file': str(outside / 'flags.yaml')}),
        call('get_config', set_values={'classification.catalogs': ['satellites', str(outside / 'cfg.yaml')]}),
        call('get_config', overrides={'screening': str(outside / 'rules.txt')}),
        call('screen_hits', hits_path=str(root / 'hits.csv'), rules=str(outside / 'rules.txt')),
        call('classify_hits', hits_path=str(root / 'hits.csv'), catalogs=str(outside / 'cfg.yaml')),
    ]
    for res in refused:
        assert res.is_error and 'HYPERSETI_MCP_ROOTS' in res.content[0].text
    as_preset = ok('get_config', preset=str(outside / 'cfg.yaml'))
    assert not as_preset['valid'] and 'Unknown preset' in as_preset['errors']
    # Bundled names are not paths
    assert ok('get_config', preset='gbt', set_values={'preprocess.preflag.file': 'gbt_known_rfi'})['valid']


def test_overrides_are_config_options_only(rooted):
    _, outside = rooted
    for overrides in ({'log_output': str(outside / 'x.log')}, {'out_dir': str(outside / 'd')},
                      {'filename_out': str(outside / 'x.csv')}, {'preset': 'gbt'}):
        res = ok('get_config', overrides=overrides)
        assert not res['valid'] and next(iter(overrides)) in res['errors']


def test_error_messages_reach_the_client(tmp_path):
    bad = tmp_path / 'bad.yaml'
    bad.write_text('a: [1,\nb: }\n')
    res = ok('get_config', config_path=str(bad))
    assert not res['valid'] and 'line' in res['errors']
    data = tone_h5(tmp_path / 'a.h5')
    res = call('find_cadence_events', data_paths=[data, data], hits_paths=[VOYAGER_CSV] * 2,
               pattern='AB', method_kwargs={'nope': 1})
    assert res.is_error and 'nope' in res.content[0].text


def test_list_files_symlinks_and_missing_roots(rooted, monkeypatch):
    root, outside = rooted
    (outside / 'secret.csv').write_text('a\n1\n')
    (root / 'out').symlink_to(outside)
    (root / 'secret.csv').symlink_to(outside / 'secret.csv')
    (root / 'loop').symlink_to(root)
    (root / 'self').symlink_to(root / 'self')
    monkeypatch.setenv('HYPERSETI_MCP_ROOTS', f'{root}{os.pathsep}{root.parent}/missing')
    res = ok('list_files', recursive=True)
    assert [f['name'] for f in res['files']] == ['hits.csv'] and res['n_total'] == 1
    assert res['unreadable'] == [str(root.parent / 'missing')]


def test_convert_never_destroys_its_inputs_or_a_database(tmp_path):
    import pandas as pd
    from hyperseti.io import HitDatabase
    data = tone_h5(tmp_path / 'a.h5')
    hits = tmp_path / 'hits.csv'
    hits.write_text(open(VOYAGER_CSV).read())
    db = tmp_path / 'db.h5'
    with HitDatabase(db, mode='a') as h:
        h.add_obs('x', pd.read_csv(hits))
    for out in (db, hits, tmp_path / 'a.h5'):
        before = out.read_bytes()
        for overwrite in (False, True):
            res = call('convert_hits', hits_path=str(hits), data_path=data, to='dat',
                       output_path=str(out), overwrite=overwrite)
            assert res.is_error and out.read_bytes() == before

    # A failed conversion keeps the previous output, and leaves no temporary file
    old = tmp_path / 'old.dat'
    old.write_text('old')
    bad_hits = tmp_path / 'bad.csv'
    bad_hits.write_text('a\n1\n')
    names = sorted(os.listdir(tmp_path))
    assert call('convert_hits', hits_path=str(bad_hits), data_path=data, to='dat',
                output_path=str(old), overwrite=True).is_error
    assert old.read_text() == 'old' and sorted(os.listdir(tmp_path)) == names
    ok('convert_hits', hits_path=str(hits), data_path=data, to='dat', output_path=str(old), overwrite=True)
    assert 'Top_Hit' in old.read_text()


def test_annotated_hits_are_not_saved_as_dat(tmp_path):
    out = tmp_path / 'o.dat'
    res = call('screen_hits', hits_path=VOYAGER_CSV, output_path=str(out))
    assert res.is_error and 'convert_hits' in res.content[0].text and not out.exists()


def test_cadence_pattern_first_letter_is_on(tmp_path):
    import pandas as pd
    files = [tone_h5(tmp_path / f'{i}.h5', seed=i) for i in range(2)]
    hits = pd.read_csv(VOYAGER_CSV)
    hits.to_csv(tmp_path / 'on.csv', index=False)
    hits.iloc[:0].to_csv(tmp_path / 'off.csv', index=False)
    for pattern in ('AB', 'ab', 'XY'):
        res = ok('find_cadence_events', data_paths=files, pattern=pattern,
                 hits_paths=[str(tmp_path / 'on.csv'), str(tmp_path / 'off.csv')])
        assert [s['role'] for s in res['scans']] == ['ON', 'OFF']


def test_summary_is_valid_json_with_infinite_snr(tmp_path):
    import pandas as pd
    hits = pd.read_csv(VOYAGER_CSV)
    hits.loc[0, 'snr'] = np.inf
    path = tmp_path / 'inf.csv'
    hits.to_csv(path, index=False)
    text = call('read_hits', hits_path=str(path), summary_only=True).content[0].text
    assert 'Infinity' not in text and 'NaN' not in text
    assert json.loads(text)['summary']['snr']['max'] is None


def test_inspect_file_recommends_the_auto_gulp_size(tmp_path):
    from hyperseti.test_data import voyager_h5
    assert ok('inspect_file', path=voyager_h5)['recommended_gulp_size'] == 2**18


def test_tools_that_write_say_so():
    async def _run():
        async with Client(mcp) as client:
            return (await client.list_tools()).tools
    for tool in anyio.run(_run):
        writes = {'overwrite', 'save_path', 'output_path'} & set(tool.input_schema['properties'])
        assert tool.annotations.read_only_hint == (not writes), tool.name
        assert tool.annotations.destructive_hint == bool(writes), tool.name


def test_parallel_plots_do_not_mix(tmp_path):
    data = tone_h5(tmp_path / 'a.h5')
    requests = [{'data_path': data, 'reduce': reduce, 'dpi': 50} for reduce in ('mean', 'max', 'std')] * 2

    async def _run(parallel):
        out = [None] * len(requests)
        async with Client(mcp) as client:
            async def one(i):
                res = await client.call_tool('plot_spectrum', requests[i])
                assert not res.is_error, res.content[0].text
                out[i] = res.content[0].data
            if parallel:
                async with anyio.create_task_group() as tg:
                    for i in range(len(requests)):
                        tg.start_soon(one, i)
            else:
                for i in range(len(requests)):
                    await one(i)
        return out
    serial = anyio.run(_run, False)
    assert len(set(serial)) == 3
    assert anyio.run(_run, True) == serial


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_run_search_checks_outputs_before_searching(tmp_path, monkeypatch):
    data = tone_h5(tmp_path / 'a.h5')
    db = str(tmp_path / 's.hitdb')
    assert ok('run_search', path=data, overrides=SEARCH, output_path=db)['n_hits'] >= 1
    stamps = tmp_path / 'r.stamps.h5'
    stamps.write_text('keep')

    def _no_search(*args, **kwargs):
        raise AssertionError('searched before checking the outputs')
    monkeypatch.setattr('hyperseti.pipeline.workers.search_gulps', _no_search)
    res = call('run_search', path=data, overrides=SEARCH, output_path=db)
    assert res.is_error and 'already holds' in res.content[0].text
    res = call('run_search', path=data, overrides=SEARCH, output_path=str(tmp_path / 'r.csv'),
               set_values={'output.stamps.enabled': True})
    assert res.is_error and 'r.stamps.h5 exists' in res.content[0].text
    assert stamps.read_text() == 'keep'


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_searches_release_gpu_memory(tmp_path):
    import gc
    import cupy as cp
    pool = cp.get_default_memory_pool()
    gc.collect()
    pool.free_all_blocks()
    before = pool.total_bytes()
    ok('run_search', path=tone_h5(tmp_path / 'a.h5'), overrides=SEARCH)
    assert pool.total_bytes() - before < 2**22


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_batch_search_output_checks(tmp_path):
    (tmp_path / 'sub').mkdir()
    files = [tone_h5(tmp_path / 'a.h5'), tone_h5(tmp_path / 'sub' / 'a.h5', seed=2)]
    for overwrite in (False, True):
        res = call('run_batch_search', paths=files, overrides=SEARCH, overwrite=overwrite,
                   output_path=str(tmp_path / 'b.hitdb'))
        assert res.is_error and "'a.h5'" in res.content[0].text
    res = call('run_batch_search', paths=files[:1], overrides=SEARCH, output_path=str(tmp_path / 'b.csv'))
    assert res.is_error and not (tmp_path / 'b.csv').exists()
    # Without an output there is nothing to collide
    assert ok('run_batch_search', paths=files, overrides=SEARCH)['n_succeeded'] == 2


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_search_cadence_keeps_other_observations(tmp_path):
    import pandas as pd
    from hyperseti.io import HitDatabase
    files = [tone_h5(tmp_path / 'on.h5'), tone_h5(tmp_path / 'off.h5', tone=False)]
    db_out = tmp_path / 'survey.hitdb'
    with HitDatabase(db_out, mode='a') as db:
        db.add_obs('earlier', pd.read_csv(VOYAGER_CSV))
    for overwrite in (False, True):
        res = ok('search_cadence', paths=files, pattern='AB', overrides=SEARCH, db_out=str(db_out),
                 overwrite=overwrite)
        assert res['n_events'] == 1
        with HitDatabase(db_out) as db:
            assert set(db.list_obs()) == {'earlier', 'on.h5', 'off.h5'}


def test_mcp_server_fixes(tmp_path, monkeypatch):
    import asyncio
    import numpy as np
    import pandas as pd
    from hyperseti import mcp_server
    from hyperseti.thirdparty.sigproc import to_sigproc_keyword

    monkeypatch.setenv('HYPERSETI_MCP_ROOTS', str(tmp_path))

    df = pd.DataFrame({
        'snr': [10.0, 20.0, 30.0],
        'screen_pass': pd.Series([True, False, pd.NA], dtype='boolean'),
    })
    summ = mcp_server._summarize_hits(df)
    assert summ['screen_pass'] == {'pass': 1, 'fail': 1}

    df_nan = pd.DataFrame({'snr': [10.0, 20.0], 'screen_pass': [True, np.nan]})
    assert mcp_server._summarize_hits(df_nan)['screen_pass'] == {'pass': 1, 'fail': 0}

    csv_out = tmp_path / 'saved.csv'
    df_with_idx = pd.DataFrame({'hit_index': [5, 9], 'snr': [20.0, 10.0], 'f_start': [1420.1, 1420.2]})
    mcp_server._save_hit_table(df_with_idx, str(csv_out), overwrite=True)
    reloaded = pd.read_csv(csv_out)
    assert 'hit_index' not in reloaded.columns
    reindexed = mcp_server._with_hit_index(df_with_idx)
    assert reindexed['hit_index'].tolist() == [0, 1]

    fil = tmp_path / 'spec.fil'
    hdr = (
        to_sigproc_keyword('HEADER_START')
        + to_sigproc_keyword('nchans', 64)
        + to_sigproc_keyword('nifs', 1)
        + to_sigproc_keyword('nbits', 32)
        + to_sigproc_keyword('fch1', 1420.0)
        + to_sigproc_keyword('foff', -0.01)
        + to_sigproc_keyword('tstart', 59046.0)
        + to_sigproc_keyword('tsamp', 1.0)
        + to_sigproc_keyword('HEADER_END')
    )
    fil.write_bytes(hdr + np.ones((4, 1, 64), dtype='<f4').tobytes())
    with pytest.raises(ValueError, match='outside the band'):
        asyncio.run(mcp_server.plot_spectrum(str(fil), f_min_mhz=1500.0))

    if HAS_CUPY:
        import cupy as cp
        monkeypatch.setattr(cp.cuda.runtime, 'getDeviceCount',
                            lambda: (_ for _ in ()).throw(cp.cuda.runtime.CUDARuntimeError(100)))
        st = mcp_server.hyperseti_status()
        assert st['gpu_search_available'] is False and st['gpus'] == []
