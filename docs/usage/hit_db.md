# Storing hits with HitDatabase

Hyperseti can store hits from many observations in one hit database, through the
`hyperseti.io.hit_db.HitDatabase` class. Each observation keeps its hit table, the pipeline config that
produced it, and the path of its input file, so you can return to the data later.

New hit databases are stored as [Parquet](https://parquet.apache.org/): a directory with one Parquet file
per observation (see [data model](#data-model)). Any Parquet reader, such as pandas, pyarrow, DuckDB,
Polars or R, can read a whole survey's hits without hyperseti, and reading or querying many observations
is about ten times faster than with the older HDF5 layout. Databases in the HDF5 layout (one file) are still
read and written; a new database is HDF5 only if its name ends in `.h5` or `.hdf5`, or you pass
`format='hdf5'`. `hyperseti_convert_hitdb old.hitdb new.hitdb` converts an HDF5 database to Parquet.

The simplest way to create a hit database is to give `find_et` an output name ending in `.hitdb`:

```python
hit_browser = find_et(voyager_h5, config, gulp_size=2**18, filename_out='voyager.hitdb')
```

`find_et` opens the output file in append mode and stores the hits as one observation, named by its
`obs_id` argument (default: the input file's basename), keeping any other observations already in the file.
Searching the same file again replaces its observation (with a warning), unless `overwrite_obs=False`,
which raises `FileExistsError` instead. To search many files into one database, use
`hyperseti.survey.find_et_batch(files, config, filename_out='survey.hitdb', gpu_id=[0, 1])` or
`findET *.h5 -o survey.hitdb`. You can also open a database yourself and add each hit table:

```python
import os
from hyperseti.io.hit_db import HitDatabase

with HitDatabase('survey.hitdb', mode='a') as db:
    for fn in filenames:
        hit_browser = find_et(fn, config, gulp_size=2**18)
        db.add_obs(
            os.path.basename(fn), hit_browser.hit_table,
            input_filename=fn, config=config, overwrite=True,
        )
```

`HitDatabase(filename, mode='r', format='auto')` works without a GPU and supports `mode='r'` (read-only),
`mode='r+'` (read and write an existing database), `mode='a'` (append / create if missing), `mode='w'`
(create, removing any existing observations) and `mode='x'` (create, fail if it exists), as well as context
managers (`with HitDatabase(...) as db:`), `len(db)`, `obs_id in db`, and `db[obs_id]`. `db.format` is
`'parquet'` or `'hdf5'`. An existing database is always opened in its own layout. Parquet files are
compressed with `zstd`, HDF5 numeric datasets with `lzf` (`add_obs(..., compression=...)` changes this).
A Parquet database refuses to take over a directory that is not empty and has no hit database manifest.

A `HitDatabase` provides the following methods:

* `list_obs()`: list the observations in the database.
* `add_obs(obs_id, hit_table, input_filename=None, config=None, overwrite=False, store_path=True, include_user=False)`: add an observation (set `overwrite=True` to replace an existing `obs_id`). The input file's name and absolute directory are stored so `browse_obs()` can reload the data; pass `store_path=False` to keep the directory, which can contain your username, out of a database you will share. The username, host name and working directory are only stored with `include_user=True`.
* `remove_obs(obs_id)`: delete an observation from the database.
* `get_obs(obs_id, columns=None)`: return an observation's hit table as a DataFrame (optionally only some columns).
* `get_obs_schema(obs_id)`: return the description, units and dtype stored with each column.
* `get_obs_config(obs_id)`: return the pipeline config used for the observation, if stored (configs from older hyperseti versions are migrated to the current layout).
* `get_obs_metadata(obs_id)`: return metadata about the observation, such as the input file path, `created_at`, and hyperseti version.
* `summary()`: return a DataFrame with per-observation hit counts, max S/N, frequency range, source path, and timestamp.
* `to_dataframe(obs_ids=None, columns=None)`: concatenate hit tables across observations, with an `obs_id` column first. A column that only some observations have (such as `ddsk` or the per-beam columns) is null for the others.
* `query(expr, obs_ids=None)`: evaluate a Pandas query across multiple observations at once.
* `browse_obs(obs_id, data_array=None, data_dir=None)`: return a [`HitBrowser`](hit_browser.md) for the observation (pass `data_dir` if files were moved or copied onto another machine; the stored directory is tried if the file is not in `data_dir`).

For interactive analysis, `summary()`, `query()`, and `browse_obs()` are the fastest entry points.

## Data model

### Parquet layout (default)

A Parquet hit database is a directory. Each observation is one Parquet file in a
[Hive-partitioned](https://arrow.apache.org/docs/python/dataset.html#hive-partitioning) layout, so
readers that understand partitions add an `obs_id` column:

```
survey.hitdb/
├── _hitdb.yaml                                  manifest: identifies the directory as a hit database
├── obs_id=guppi_59046_80036_0011.h5/
│   └── hits.parquet                             one observation's hit table
├── obs_id=scan%201.h5/                          obs_id is URI-encoded ('scan 1.h5')
│   └── hits.parquet
└── ...
```

The manifest `_hitdb.yaml` holds `format: HYPERSETI_DB`, `layout: parquet`, `layout_version: 1` and the
hyperseti version that created the directory. Parquet readers skip files starting with `_`, so it does not
get in the way of reading the directory as a dataset.

Each `hits.parquet` file holds one row per hit:

* **Columns** have the dtypes in the [schema](#database-schema) (for example `snr` is `float32` and
  `channel_idx` is `int32`; text columns are UTF-8 strings). An integer or boolean column with missing
  values is stored as nullable. Columns not in the schema are kept with their own dtype.
* **Column metadata**: each column's Arrow field metadata holds its `description` and `units` from the
  schema, so the file documents itself.
* **File metadata**: the footer's key-value metadata holds the provenance and config, each key prefixed
  with `hyperseti.`:

  | Key | Content |
  |---|---|
  | `hyperseti.obs_id` | Observation name (the partition value, decoded). |
  | `hyperseti.hyperseti_version`, `hyperseti.python_version` | Software that wrote the file. |
  | `hyperseti.created_at` | Creation time, UTC, ISO 8601. |
  | `hyperseti.input_filename` | Input data file name. |
  | `hyperseti.input_filepath` | Its absolute directory (omitted with `store_path=False`). |
  | `hyperseti.pipeline_config` | The [pipeline config](config.md) used, as YAML. |
  | `hyperseti.username`, `hyperseti.host`, `hyperseti.workdir` | Only with `include_user=True`. |

Each file is written to a temporary name in its partition directory and then renamed, so a reader never
sees a half-written observation, and replacing an observation (`overwrite=True`) replaces one file.

Reading a hit database without hyperseti:

```python
import pyarrow as pa, pyarrow.dataset as ds
part = ds.partitioning(pa.schema([('obs_id', pa.string())]), flavor='hive')
hits = ds.dataset('survey.hitdb', format='parquet', partitioning=part).to_table(
    filter=ds.field('snr') > 25).to_pandas()
```

```sql
-- DuckDB
SELECT obs_id, f_start, drift_rate, snr
FROM read_parquet('survey.hitdb/*/hits.parquet', hive_partitioning = true, union_by_name = true)
WHERE snr > 25;
```

Give the `obs_id` partition an explicit string type (as above), or a reader may guess that observation
names made of digits are integers. When observations have different columns, ask the reader to unify
them (`union_by_name` in DuckDB, `promote_options='permissive'` with `pyarrow.concat_tables`).

### HDF5 layout

An HDF5 hit database is one file. Each observation is a group in the root, and its hit table is stored as
a column store, with one dataset per column:

```
GROUP "/" {
    GROUP "proxima_cen" {
        DATASET "beam_idx"
        DATASET "boxcar_size"
        DATASET "snr"
        DATASET ...}
    GROUP "alpha_cen" {
        DATASET "beam_idx"
        DATASET "boxcar_size"
        DATASET "snr"
        DATASET ...}
    GROUP ... {
        DATASET ...
    }
}
```

These attributes in the root group identify the file format, where `VERSION` is the hyperseti version that
wrote the file:

```
CLASS = 'HYPERSETI_DB'
VERSION = 'X.Y.Z'
```

Each dataset has the column's `description` and `units` as attributes, and each observation group holds
the same metadata as the Parquet footer (without the `hyperseti.` prefix) as group attributes. For an HDF5
database, `db.h5` is the open `h5py.File`.

### Converting between layouts

```bash
hyperseti_convert_hitdb old.hitdb survey.hitdb                 # HDF5 -> Parquet
hyperseti_convert_hitdb survey.hitdb copy.h5 --format auto     # back to HDF5 (from the .h5 name)
```

`hyperseti.io.hit_db.convert_hit_database(src, dst, format='parquet', overwrite_obs=False)` does the same
in Python. Hit tables and all metadata (including `created_at`) are copied unchanged; an observation that
`dst` already holds raises `ValueError` unless `overwrite_obs=True`.

## Database schema

The file `hyperseti/io/hit_db_schema.yml` describes every column a hit table can contain, with its data
type, units, and whether every hit table must have it. Both layouts store each column with this dtype,
description and units. Columns marked `mandatory: false` appear only when the matching option is enabled;
for example, `blk_sk` needs `config['preprocess']['block_sk']['enabled']`. In the
`bX_...` and `..._cY` names, `X` is the beam index and `Y` is the polynomial coefficient index. The
[hit table columns](../pipeline/hitsearch.md#hit-table-columns) section explains how the pipeline computes them.

```{literalinclude} ../../hyperseti/io/hit_db_schema.yml
:language: yaml
```
