"""Tests for the MCP server (hyperseti.mcp_server), called through an in-process MCP client."""
from __future__ import annotations

import base64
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
    return res.structured_content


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
    assert set(tools) == {'hyperseti_status', 'inspect_file', 'get_config', 'run_search', 'read_hits',
                          'list_observations', 'screen_hits', 'plot_hit', 'convert_hits',
                          'search_cadence'}
    assert tools['read_hits'].annotations.read_only_hint
    assert not tools['run_search'].annotations.read_only_hint


def test_status():
    res = ok('hyperseti_status')
    assert 'standard' in res['presets']
    assert res['gpu_search_available'] in (True, False)


def test_get_config_valid_and_invalid():
    res = ok('get_config', preset='gbt', overrides={'max_dd': 4.0})
    assert res['valid']
    assert 'max_dd: 4.0' in res['config_yaml'] and 'gbt_seticore2' in res['config_yaml']
    bad = ok('get_config', overrides={'max_dd': 1.0, 'min_dd': 3.0})
    assert not bad['valid'] and 'min_dd' in bad['errors']
    assert res['warnings'] == []
    # Any option by dotted key, with warnings for settings that do nothing
    res = ok('get_config', set_values={'dedoppler.plan': 'optimal',
                                       'preprocess.normalize.bandpass.moving_average.n_iter': 5})
    assert res['valid'] and 'plan: optimal' in res['config_yaml']
    assert any('moving_average' in w for w in res['warnings'])
    bad = ok('get_config', set_values={'dedoppler.bogus': 1})
    assert not bad['valid'] and 'dedoppler.bogus' in bad['errors']


def test_inspect_file(small_h5):
    res = ok('inspect_file', path=str(small_h5))
    assert (res['n_time'], res['n_beam'], res['n_chan']) == (8, 1, 4096)
    assert res['source'] == 'TEST'
    assert res['channel_width_hz'] == pytest.approx(-2.8)
    assert res['drift_resolution_hz_s'] == pytest.approx(2.8 / (18.0 * 7))


def test_read_hits_query_sort_limit():
    res = ok('read_hits', hits_path=VOYAGER_CSV, query='snr < 500', sort_by='f_start',
             ascending=True, limit=1, columns=['hit_index', 'f_start', 'snr'])
    assert res['n_total'] == 3 and res['n_selected'] == 2
    assert len(res['hits']) == 1 and set(res['hits'][0]) == {'hit_index', 'f_start', 'snr'}
    # hit_index is the row in the stored table, which is sorted by snr
    assert res['hits'][0]['hit_index'] in (1, 2)


def test_screen_hits():
    res = ok('screen_hits', hits_path=VOYAGER_CSV, rules='gbt_seticore2')
    assert res['n_hits'] == 3
    assert 0 <= res['n_pass'] <= 3
    assert set(res['n_failing_by_rule']) >= {'zero_drift', 'hit_sk'}


def test_allowed_roots(tmp_path, monkeypatch):
    monkeypatch.setenv('HYPERSETI_MCP_ROOTS', str(tmp_path))
    res = call('read_hits', hits_path=VOYAGER_CSV)
    assert res.is_error and 'HYPERSETI_MCP_ROOTS' in res.content[0].text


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


def test_resources():
    async def _run():
        async with Client(mcp) as client:
            schema = await client.read_resource('hyperseti://config/schema')
            preset = await client.read_resource('hyperseti://config/preset/cadence')
            return schema.contents[0].text, preset.contents[0].text
    schema, preset = anyio.run(_run)
    assert 'dedoppler' in schema
    assert 'plan: optimal' in preset


def test_plot_hit_voyager():
    from hyperseti.test_data import voyager_h5
    res = call('plot_hit', data_path=voyager_h5, hits_path=VOYAGER_CSV, hit_index=0, plot='waterfall')
    assert not res.is_error, res.content[0].text
    assert base64.b64decode(res.content[0].data)[:8] == b'\x89PNG\r\n\x1a\n'
    bad = call('plot_hit', data_path=voyager_h5, hits_path=VOYAGER_CSV, hit_index=99)
    assert bad.is_error and 'out of range' in bad.content[0].text


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_run_search_voyager(tmp_path):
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
    dat = ok('convert_hits', hits_path=str(out), data_path=voyager_h5, to='dat',
             output_path=str(tmp_path / 'voyager.dat'))
    assert os.path.exists(dat['output_path'])


def test_search_needs_gpu(monkeypatch, small_h5):
    monkeypatch.setattr('hyperseti.HAS_CUPY', False)
    res = call('run_search', path=str(small_h5))
    assert res.is_error and 'GPU' in res.content[0].text
