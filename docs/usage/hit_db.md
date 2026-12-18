# Storing hits with HitDatabase

Hyperseti can store hits from many observations in one HDF5 file, called a hit database, through the
`hyperseti.io.hit_db.HitDatabase` class. Each observation keeps its hit table, the pipeline config that
produced it, and the path of its input file, so you can return to the data later.

The simplest way to create a hit database is to give `find_et` an output file name ending in `.hitdb` or `.h5`:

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

`HitDatabase` works without a GPU and supports `mode='r'` (read-only), `mode='a'` (append / create if missing),
and `mode='w'` (truncate and recreate), as well as context managers (`with HitDatabase(...) as db:`),
`len(db)`, `obs_id in db`, and `db[obs_id]`. Datasets are compressed with `lzf` and record `created_at` metadata.

A `HitDatabase` provides the following methods:

* `list_obs()`: list the observations in the database.
* `add_obs(obs_id, hit_table, input_filename=None, config=None, overwrite=False, store_path=True, include_user=False)`: add an observation (set `overwrite=True` to replace an existing `obs_id`). The input file's name and absolute directory are stored so `browse_obs()` can reload the data; pass `store_path=False` to keep the directory, which can contain your username, out of a database you will share. The username, host name and working directory are only stored with `include_user=True`.
* `remove_obs(obs_id)`: delete an observation from the database.
* `get_obs(obs_id)`: return an observation's hit table as a DataFrame.
* `get_obs_schema(obs_id)`: return a description of each column, from the schema below.
* `get_obs_config(obs_id)`: return the pipeline config used for the observation, if stored.
* `get_obs_metadata(obs_id)`: return metadata about the observation, such as the input file path, `created_at`, and hyperseti version.
* `summary()`: return a DataFrame with per-observation hit counts, max S/N, frequency range, source path, and timestamp.
* `to_dataframe(obs_ids=None)`: concatenate hit tables across multiple observations with an `obs_id` column.
* `query(expr, obs_ids=None)`: evaluate a Pandas query across multiple observations at once.
* `browse_obs(obs_id, data_array=None, data_dir=None)`: return a [`HitBrowser`](hit_browser.md) for the observation (pass `data_dir` if files were moved or copied onto another machine; the stored directory is tried if the file is not in `data_dir`).

For interactive analysis, `summary()`, `query()`, and `browse_obs()` are the fastest entry points.

## Data model

Within the HDF5 file, each observation is a group in the root, and its hit table is stored as a column
store, with one dataset per column:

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

Each observation group may also hold the path of its input data file and a copy of the YAML
[pipeline config](config.md) used to produce it. Any other metadata are stored as attributes of the group.

## Database schema

The file `hyperseti/io/hit_db_schema.yml` describes every column a hit table can contain, with its data
type, units, and whether every hit table must have it. Columns marked `mandatory: false` appear only when
the matching option is enabled; for example, `blk_sk` needs `config['preprocess']['blk_sk']`. In the
`bX_...` and `..._cY` names, `X` is the beam index and `Y` is the polynomial coefficient index. The
[hit table columns](../pipeline/hitsearch.md#hit-table-columns) section explains how the pipeline computes them.

```{literalinclude} ../../hyperseti/io/hit_db_schema.yml
:language: yaml
```
