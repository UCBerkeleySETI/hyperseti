from hyperseti.io.hit_db import HitDatabase, generate_metadata, get_col_schema
from hyperseti.config import load_config
from hyperseti.io import from_h5
from hyperseti.viz import HitBrowser


import pandas as pd
from pprint import pprint
import os
import shutil
import h5py

import pytest

from hyperseti.test_data import voyager_h5, voyager_csv, voyager_yaml

def test_hit_db():
    try:
        db = HitDatabase('test_db.h5', mode='w')

        df = pd.read_csv(voyager_csv)
        print(df)

        db.add_obs('voyager', df)
        db.add_obs('voyager_dupe', df)
        db.add_obs('voyager_with_yaml', df, config=load_config(voyager_yaml))

        print(db.list_obs())

        df_in_db = db.get_obs('voyager')
        print(df_in_db)

        del(db)

        db = HitDatabase('test_db.h5', mode='r')
        print(db.list_obs())
        df_in_db = db.get_obs('voyager')
        print(df_in_db)
        
        pprint(db.get_obs_metadata('voyager'))

        df_in_db2 = db.get_obs('voyager_with_yaml')
        config_roundtrip = db.get_obs_config('voyager_with_yaml')

        pprint(config_roundtrip)

    finally:
        if os.path.exists('test_db.h5'):
            os.remove('test_db.h5')

def test_generate_metadata():
    pprint(generate_metadata())

@pytest.mark.parametrize('dbfn', ['test_browser.hitdb', 'test_browser.h5'])   # Parquet, HDF5
def test_browser(dbfn):
    try:
        # Create a db from a HitBrowser
        darr = from_h5(voyager_h5)
        v = pd.read_csv(voyager_csv)
        hb = HitBrowser(darr, v)
        hb.to_db(dbfn, 'test_obs')

        # Load a HitBrowser from the db
        db = HitDatabase(dbfn)
        hb2 = db.browse_obs('test_obs')
        print(hb2)
        print(hb2.data_array)
        print(hb2.hit_table)

        # Test with manual data_array pairing
        hb3 = db.browse_obs('test_obs', data_array=darr)

        db.close()
        # catch exception
        with pytest.raises(FileNotFoundError):
            db = HitDatabase(dbfn, mode='r+')
            db.add_obs('test_obs', v, input_filename='MISSING.DATA', overwrite=True)
            hb4 = db.browse_obs('test_obs')
            print(hb4.data_array)
    finally:
        if os.path.isdir(dbfn):
            shutil.rmtree(dbfn)
        elif os.path.exists(dbfn):
            os.remove(dbfn)

def test_col_schema():
    cs = get_col_schema('b101_gulp_poly_c9')
    print(cs)
    assert(cs['description'] == 'Polynomial fit coefficient 9 (c9), beam 101 (b101)')

    with pytest.raises(KeyError):
        cs = get_col_schema('unknown_column')

def test_read_back_col_schema():
    dbfn = 'test_db.h5'
    try:
        # Create database
        db = HitDatabase(dbfn, mode='w')
        df = pd.read_csv(voyager_csv)
        print(df)
        db.add_obs('voyager', df)

        schema_out = db.get_obs_schema('voyager')
        pprint(schema_out)

        del(db)  # Close h5 file

        h = h5py.File('test_db.h5')
        print(list(h.items()))

        print(list(h['voyager/snr'].attrs.items()))
        print(list(h['voyager/drift_rate'].attrs.items()))
    finally:
        if os.path.exists(dbfn):
            os.remove(dbfn)


@pytest.mark.parametrize("db_name", ["survey.hitdb", "survey.h5"])     # Parquet, HDF5
def test_hit_db_lifecycle_queries_and_schema(tmp_path, db_name):
    from hyperseti.io.hit_db_schema import get_schema
    from ._helpers import _make_hits_df, _make_synthetic_h5

    h5_path = tmp_path / "obs.h5"
    _make_synthetic_h5(h5_path)
    hits = _make_hits_df()
    db_path = tmp_path / db_name

    assert get_col_schema("signal_extent")["units"] == "Hz"
    assert "_schema_path" not in get_schema()
    with pytest.raises(KeyError):
        get_col_schema("sub_b0_col")

    md = generate_metadata()
    assert "created_at" in md and "username" not in md

    with HitDatabase(db_path, mode="a") as db:
        db.add_obs("obs1", hits, input_filename=h5_path, config={"dedoppler": {"max_dd": 5.0}})
        assert "obs1" in db
        assert len(db) == 1
        if db.format == "hdf5":
            assert db.h5.attrs["CLASS"] == "HYPERSETI_DB"
        else:
            assert db.h5 is None and os.path.isfile(db_path / "_hitdb.yaml")

        with pytest.raises(ValueError, match="overwrite=True"):
            db.add_obs("obs1", hits)

        db.add_obs("obs1", hits.iloc[:2], input_filename=h5_path,
                   config={"dedoppler": {"max_dd": 5.0}}, overwrite=True)
        db.add_obs("obs2", hits.iloc[1:2], input_filename=h5_path)
        assert len(db) == 2

        summary = db.summary()
        assert list(summary["obs_id"]) == ["obs1", "obs2"]
        assert list(summary["n_hits"]) == [2, 1]

        all_df = db.to_dataframe()
        assert len(all_df) == 3
        assert "obs_id" in all_df.columns

        q_df = db.query("snr >= 45")
        assert len(q_df) == 1

        obs2_df = db["obs2"]
        assert list(obs2_df["note"]) == ["edge"]
        assert db.get_obs_config("obs2") is None
        assert db.get_obs_config("obs1")["dedoppler"]["max_dd"] == 5.0
        assert "HitDatabase" in db._repr_html_()

        db.remove_obs("obs2")
        assert "obs2" not in db

    assert "(closed)" in repr(db)
    assert "(closed)" in db._repr_html_()
    db.close()

    moved_dir = tmp_path / "moved"
    moved_dir.mkdir()
    moved_h5 = moved_dir / "obs.h5"
    h5_path.rename(moved_h5)

    with HitDatabase(db_path, mode="r") as db:
        with pytest.raises(FileNotFoundError, match="data_array="):
            db.browse_obs("obs1")
        with db.browse_obs("obs1", data_dir=moved_dir) as hb:
            assert len(hb) == 2
            assert hb.config["dedoppler"]["max_dd"] == 5.0


def test_metadata_has_no_user_details_by_default():
    md = generate_metadata()
    assert not {'username', 'host', 'workdir'} & set(md)
    md_user = generate_metadata(include_user=True)
    assert {'username', 'host', 'workdir'} <= set(md_user)


def test_add_obs_privacy_options(tmp_path):
    from ._helpers import _make_hits_df

    hits = _make_hits_df()
    with HitDatabase(tmp_path / 'db.hitdb', mode='w') as db:
        db.add_obs('a', hits, input_filename=tmp_path / 'obs.h5')
        db.add_obs('b', hits, input_filename=tmp_path / 'obs.h5', store_path=False)
        db.add_obs('c', hits, input_filename=tmp_path / 'obs.h5', include_user=True)
        a, b, c = (db.get_obs_metadata(k) for k in 'abc')
    assert a['input_filepath'] == str(tmp_path) and 'username' not in a
    assert 'input_filepath' not in b and b['input_filename'] == 'obs.h5'
    assert 'username' in c and 'host' in c


def test_browse_obs_falls_back_to_stored_path(tmp_path):
    from ._helpers import _make_hits_df, _make_synthetic_h5

    h5_path = tmp_path / 'obs.h5'
    _make_synthetic_h5(h5_path)
    empty = tmp_path / 'empty'
    empty.mkdir()
    with HitDatabase(tmp_path / 'db.hitdb', mode='w') as db:
        db.add_obs('obs', _make_hits_df(), input_filename=h5_path)
        with db.browse_obs('obs', data_dir=empty) as hb:
            assert len(hb) == 3


def _db_make_hits(channels=(700,), drift_rate=0.0, **columns) -> pd.DataFrame:
    import numpy as np

    chan = np.asarray(channels)
    return pd.DataFrame({
        'snr': 20.0, 'f_start': 1000.0 + chan * (-2.0e-6), 'drift_rate': drift_rate,
        'channel_idx': chan, 'gulp_channel_idx': chan, 'beam_idx': 0, **columns,
    })


@pytest.mark.parametrize('name', ['db.hitdb', 'db.h5'])
def test_missing_ints_and_bools_survive_storage(tmp_path, name):
    import numpy as np

    hits = _db_make_hits((1, 2, 3), n_blank=[1, np.nan, 3],
                         screen_pass=pd.Series([True, False, np.nan], dtype=object))
    with HitDatabase(tmp_path / name, 'a') as db:
        db.add_obs('o', hits)
        out = db.get_obs('o')
    np.testing.assert_array_equal(out['n_blank'].to_numpy(dtype='float64'), [1, np.nan, 3])
    assert out['screen_pass'].tolist() == [True, False, None]


def test_missing_values_survive_conversion(tmp_path):
    import numpy as np
    from hyperseti.io.hit_db import convert_hit_database

    hits = _db_make_hits((1, 2), n_blank=[1, np.nan], screen_pass=pd.Series([True, None], dtype='boolean'))
    with HitDatabase(tmp_path / 'a.hitdb', 'a') as db:
        db.add_obs('dir/o', hits)
    convert_hit_database(tmp_path / 'a.hitdb', tmp_path / 'b.h5', format='hdf5')
    convert_hit_database(tmp_path / 'b.h5', tmp_path / 'c.hitdb')
    with HitDatabase(tmp_path / 'a.hitdb') as a, HitDatabase(tmp_path / 'c.hitdb') as c:
        assert c.list_obs() == ['dir%2Fo']
        pd.testing.assert_frame_equal(a.get_obs('dir/o'), c.get_obs('dir%2Fo'))


def test_hdf5_failed_overwrite_keeps_old_observation(tmp_path):
    with HitDatabase(tmp_path / 'db.h5', 'a') as db:
        db.add_obs('o', _db_make_hits((1, 2)), config={'dedoppler': {'max_dd': 1.0}})
        with pytest.raises(ValueError):
            db.add_obs('o', _db_make_hits((1, 2), n_blank=['a', 'b']), overwrite=True)
        assert db.list_obs() == ['o'] and list(db.h5) == ['o']
        assert db.get_obs('o')['channel_idx'].tolist() == [1, 2]
        assert 'pipeline_config' in db.get_obs_metadata('o')


@pytest.mark.parametrize('mode', ['r', 'r+', 'a', 'w'])
@pytest.mark.parametrize('attrs', [{'CLASS': 'FILTERBANK'}, {}])
def test_hdf5_data_file_is_not_a_hit_database(tmp_path, mode, attrs):
    import numpy as np

    with h5py.File(tmp_path / 'raw.h5', 'w') as h5:
        h5['data'] = np.zeros((4, 1, 8))
        h5.attrs.update(attrs)
    with pytest.raises(ValueError, match='not a hyperseti hit database'):
        HitDatabase(tmp_path / 'raw.h5', mode)
    with h5py.File(tmp_path / 'raw.h5') as h5:
        assert list(h5) == ['data'] and dict(h5.attrs) == attrs


@pytest.mark.parametrize('mode', ['r', 'a'])
def test_hdf5_database_without_class_attribute(tmp_path, mode):
    with h5py.File(tmp_path / 'old.h5', 'w') as h5:
        for col, values in _db_make_hits((1, 2)).items():
            h5[f'obs/{col}'] = values.to_numpy()
    with HitDatabase(tmp_path / 'old.h5', mode) as db:
        assert db.list_obs() == ['obs']
        assert len(db.get_obs('obs')) == 2


def test_hdf5_obs_id_with_slash(tmp_path):
    with HitDatabase(tmp_path / 'db.h5', 'a') as db:
        with pytest.raises(ValueError, match="contains '/'"):
            db.add_obs('dir/new', _db_make_hits())
        db.add_obs('tmp', _db_make_hits((1, 2)))
        db.h5.move('tmp', 'dir/old')
        assert db.list_obs() == ['dir/old']
        assert db.summary()['n_hits'].tolist() == [2]
        assert db.to_dataframe()['obs_id'].tolist() == ['dir/old'] * 2


@pytest.mark.parametrize('name', ['db.hitdb', 'db.h5'])
def test_closed_database_raises(tmp_path, name):
    with HitDatabase(tmp_path / name, 'a') as db:
        db.add_obs('o', _db_make_hits())
    for use in (db.list_obs, db.summary, lambda: db.get_obs('o'), lambda: db.add_obs('p', _db_make_hits())):
        with pytest.raises(ValueError, match='closed'):
            use()


@pytest.mark.parametrize('fmt', ['parquet', 'hdf5'])
def test_hit_db_to_dataframe_preserves_rows_when_columns_missing(tmp_path, fmt):
    path = tmp_path / ('test.h5' if fmt == 'hdf5' else 'test.hitdb')
    df1 = pd.DataFrame({'snr': [10.0, 20.0], 'f_start': [1420.1, 1420.2], 'hit_sk': [1.0, 1.1]})
    df2 = pd.DataFrame({'snr': [30.0, 40.0, 50.0], 'f_start': [1420.3, 1420.4, 1420.5]})
    with HitDatabase(str(path), mode='w', format=fmt) as db:
        db.add_obs('obs1', df1)
        db.add_obs('obs2', df2)
    with HitDatabase(str(path), mode='r') as db:
        out = db.to_dataframe(columns=['hit_sk'])
    assert len(out) == 5
    assert list(out['obs_id'].value_counts().sort_index()) == [2, 3]
    assert out.loc[out['obs_id'] == 'obs2', 'hit_sk'].isna().all()


def test_hdf5_hit_db_nullable_non_schema_column_and_legacy_nested_obs(tmp_path):
    import numpy as np

    path = tmp_path / 'nullable.h5'
    df = pd.DataFrame({
        'snr': [10.0, 20.0],
        'custom_bool': pd.Series([True, pd.NA], dtype='boolean'),
    })
    with HitDatabase(str(path), mode='w', format='hdf5') as db:
        db.add_obs('obs1', df)
    with HitDatabase(str(path), mode='r') as db:
        got = db.get_obs('obs1')
    assert len(got) == 2

    legacy = tmp_path / 'legacy.h5'
    with h5py.File(legacy, 'w') as h5:
        grp = h5.create_group('dir/obs1')
        grp.create_dataset('snr', data=np.array([12.0, 15.0], dtype='float32'))
    with HitDatabase(str(legacy), mode='r') as db:
        assert db.list_obs() == ['dir/obs1']
        assert len(db.get_obs('dir/obs1')) == 2


if __name__ == "__main__":
    test_hit_db()
    test_generate_metadata()
    test_browser()
    test_col_schema()
    test_read_back_col_schema()