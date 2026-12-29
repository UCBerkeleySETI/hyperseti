"""Tests for the Parquet hit database layout and HDF5 <-> Parquet conversion."""
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import pytest
import yaml

from hyperseti.cli.convert_hitdb import cmd_convert
from hyperseti.io.hit_db import (MANIFEST_NAME, HitDatabase, convert_hit_database,
                                 is_parquet_hit_database)


def _hits(n=4, ddsk=False, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        'snr': rng.uniform(10, 100, n),
        'f_start': 8419.0 + rng.uniform(0, 1, n),
        'drift_rate': rng.uniform(-1, 1, n),
        'channel_idx': rng.integers(0, 2**20, n),
        'beam_idx': np.zeros(n, dtype='int64'),
        'bandpass': ['moving_median'] * n,
    })
    if ddsk:
        df['ddsk'] = rng.uniform(0, 2, n)
    return df


def test_layout_on_disk_is_plain_parquet(tmp_path):
    db_path = tmp_path / 'survey.hitdb'
    odd_id = 'scan 1/ä.h5'                       # needs URI encoding in the partition name
    with HitDatabase(db_path, mode='a') as db:
        assert db.format == 'parquet' and db.h5 is None
        db.add_obs('obs_a.h5', _hits(3), input_filename='/data/obs_a.h5', config={'dedoppler': {'max_dd': 4.0}})
        db.add_obs(odd_id, _hits(2, ddsk=True))
        assert db.list_obs() == sorted(['obs_a.h5', odd_id]) and odd_id in db

    manifest = yaml.safe_load((db_path / MANIFEST_NAME).read_text())
    assert manifest['format'] == 'HYPERSETI_DB' and manifest['layout'] == 'parquet'
    assert manifest['layout_version'] == 1
    assert is_parquet_hit_database(db_path)
    assert (db_path / 'obs_id=obs_a.h5' / 'hits.parquet').is_file()
    assert (db_path / 'obs_id=scan%201%2F%C3%A4.h5' / 'hits.parquet').is_file()
    assert not [f for _, _, fs in os.walk(db_path) for f in fs if f.endswith('.tmp')]

    # Any Parquet reader sees the whole database, with obs_id from the Hive partitioning
    part = pads.partitioning(pa.schema([('obs_id', pa.string())]), flavor='hive')
    table = pads.dataset(db_path, format='parquet', partitioning=part).to_table()
    assert table.num_rows == 5 and set(table['obs_id'].to_pylist()) == {'obs_a.h5', odd_id}

    # Column dtypes follow the schema; descriptions and units travel with the columns
    schema = pq.read_schema(db_path / 'obs_id=obs_a.h5' / 'hits.parquet')
    assert schema.field('snr').type == pa.float32()
    assert schema.field('channel_idx').type == pa.int32()
    assert schema.field('bandpass').type == pa.string()
    assert schema.field('f_start').metadata[b'units'] == b'MHz'
    assert b'description' in schema.field('snr').metadata
    # Provenance and config in the footer, nothing identifying the user
    md = schema.metadata
    assert md[b'hyperseti.obs_id'] == b'obs_a.h5'
    assert md[b'hyperseti.input_filename'] == b'obs_a.h5' and md[b'hyperseti.input_filepath'] == b'/data'
    assert yaml.safe_load(md[b'hyperseti.pipeline_config']) == {'dedoppler': {'max_dd': 4.0}}
    assert b'hyperseti.created_at' in md and b'hyperseti.username' not in md


def test_read_api(tmp_path):
    db_path = tmp_path / 'survey.hitdb'
    with HitDatabase(db_path, mode='w') as db:
        db.add_obs('a', _hits(3, seed=1))
        db.add_obs('b', _hits(2, ddsk=True, seed=2), config={'hitsearch': {'threshold': 12.0}})
        db.add_obs('empty', _hits(0))

    with HitDatabase(db_path) as db:
        a = db.get_obs('a')
        assert list(a.columns[:4]) == ['snr', 'f_start', 'drift_rate', 'channel_idx']   # schema order
        assert a['snr'].dtype == np.float32 and len(a) == 3
        assert list(db.get_obs('b', columns=['snr', 'ddsk', 'missing']).columns) == ['snr', 'ddsk']
        assert len(db.get_obs('empty')) == 0

        info = db.get_obs_schema('b')
        assert info['f_start']['units'] == 'MHz' and info['snr']['dtype'] == np.float32
        assert db.get_obs_config('b') == {'hitsearch': {'threshold': 12.0}}
        assert db.get_obs_config('a') is None
        assert 'created_at' in db.get_obs_metadata('a')

        all_df = db.to_dataframe()
        assert list(all_df.columns[:2]) == ['obs_id', 'snr'] and len(all_df) == 5
        assert all_df.loc[all_df['obs_id'] == 'a', 'ddsk'].isna().all()      # column only in 'b'
        assert db.to_dataframe(obs_ids=['b'], columns=['snr'])['obs_id'].tolist() == ['b', 'b']
        assert len(db.query('snr > 0', obs_ids=['a'])) == 3

        summ = db.summary().set_index('obs_id')
        assert summ.loc['a', 'n_hits'] == 3 and summ.loc['empty', 'n_hits'] == 0
        assert np.isclose(summ.loc['a', 'max_snr'], a['snr'].max())
        assert np.isnan(summ.loc['empty', 'max_snr'])

        with pytest.raises(KeyError, match='not found'):
            db.get_obs('nope')
        with pytest.raises(OSError, match='read-only'):
            db.add_obs('c', _hits(1))
    assert '(closed)' in repr(db)


def test_nullable_and_unknown_columns(tmp_path):
    df = _hits(3)
    df['extent_lower'] = [1.0, np.nan, 3.0]          # int32 in the schema, with a missing value
    df['my_note'] = ['x', None, 'z']                 # not in the schema
    with HitDatabase(tmp_path / 'db.hitdb', mode='w') as db:
        db.add_obs('o', df)
        out = db.get_obs('o')
    assert out['extent_lower'].isna().tolist() == [False, True, False]
    assert out['my_note'].tolist() == ['x', '', 'z']


def test_modes_and_format_detection(tmp_path):
    with pytest.raises(FileNotFoundError):
        HitDatabase(tmp_path / 'missing.hitdb', mode='r')

    not_db = tmp_path / 'not_a_db'
    not_db.mkdir()
    (not_db / 'precious.txt').write_text('keep me')
    for mode in ('w', 'a', 'r'):
        with pytest.raises(ValueError, match='not a hyperseti hit database'):
            HitDatabase(not_db, mode=mode)
    assert (not_db / 'precious.txt').read_text() == 'keep me'

    db_path = tmp_path / 'db.hitdb'
    with HitDatabase(db_path, mode='x') as db:
        db.add_obs('o', _hits(2))
    with pytest.raises(FileExistsError):
        HitDatabase(db_path, mode='x')
    with HitDatabase(db_path, mode='w') as db:          # 'w' removes the observations
        assert db.list_obs() == []

    # New databases: Parquet unless the name says HDF5 (or format is given)
    with HitDatabase(tmp_path / 'x.h5', mode='a') as db:
        assert db.format == 'hdf5'
    with HitDatabase(tmp_path / 'y.hitdb', mode='a', format='hdf5') as db:
        assert db.format == 'hdf5'
    assert HitDatabase(tmp_path / 'x.h5').format == 'hdf5'          # existing file -> HDF5
    with pytest.raises(ValueError, match="format='parquet'"):
        HitDatabase(tmp_path / 'x.h5', mode='a', format='parquet')
    (tmp_path / 'junk.bin').write_bytes(b'not hdf5')
    with pytest.raises(ValueError, match='neither'):
        HitDatabase(tmp_path / 'junk.bin')
    with pytest.raises(ValueError, match='Unknown hit database format'):
        HitDatabase(tmp_path / 'z.hitdb', mode='a', format='csv')


def test_overwrite_and_remove(tmp_path):
    with HitDatabase(tmp_path / 'db.hitdb', mode='a') as db:
        db.add_obs('o', _hits(3))
        with pytest.raises(ValueError, match='overwrite=True'):
            db.add_obs('o', _hits(1))
        db.add_obs('o', _hits(1), overwrite=True)
        assert len(db.get_obs('o')) == 1
        db.remove_obs('o')
        assert 'o' not in db and len(db) == 0
        assert not (tmp_path / 'db.hitdb' / 'obs_id=o').exists()
        with pytest.raises(KeyError):
            db.remove_obs('o')


def test_convert_hdf5_to_parquet_and_back(tmp_path, capsys):
    src = tmp_path / 'old.hitdb'
    with HitDatabase(src, mode='w', format='hdf5') as db:
        db.add_obs('a', _hits(4, seed=3), input_filename='/data/a.h5', config={'dedoppler': {'min_dd': None}})
        db.add_obs('b', _hits(2, ddsk=True, seed=4))
        before = {o: db.get_obs(o) for o in db.list_obs()}
        md_before = db.get_obs_metadata('a')

    dst = tmp_path / 'new.hitdb'
    assert convert_hit_database(src, dst) == 2
    with HitDatabase(dst) as db:
        assert db.format == 'parquet' and db.list_obs() == ['a', 'b']
        for obs_id, df in before.items():
            pd.testing.assert_frame_equal(db.get_obs(obs_id), df, check_dtype=False)
            assert db.get_obs(obs_id)['snr'].dtype == np.float32
        md = db.get_obs_metadata('a')
        assert md['created_at'] == md_before['created_at']               # metadata copied unchanged
        assert md['input_filepath'] == '/data'
        assert db.get_obs_config('a')['dedoppler']['min_dd'] == 'auto'    # migrated when read

    with pytest.raises(ValueError, match='already holds'):
        convert_hit_database(src, dst)
    assert convert_hit_database(src, dst, overwrite_obs=True) == 2
    with pytest.raises(ValueError, match='must differ'):
        convert_hit_database(dst, dst)

    back = tmp_path / 'back.h5'
    cmd_convert([str(dst), str(back), '--format', 'auto'])
    assert 'Copied 2 observations' in capsys.readouterr().out
    with HitDatabase(back) as db:
        assert db.format == 'hdf5'
        pd.testing.assert_frame_equal(db.get_obs('b'), before['b'], check_dtype=False)
