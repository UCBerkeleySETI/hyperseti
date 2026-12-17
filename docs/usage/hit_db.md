# Storing hits with HitDatabase

Hyperseti can store hits from many observations in one HDF5 file, called a hit database, through the
`hyperseti.io.hit_db.HitDatabase` class. Each observation keeps its hit table, the pipeline config that
produced it, and the path of its input file, so you can return to the data later.

The simplest way to create a hit database is to give `find_et` an output file name ending in `.hitdb` or `.h5`:

```python
hit_browser = find_et(voyager_h5, config, gulp_size=2**18, filename_out='voyager.hitdb')
```

Note that `find_et` opens the output file in mode `'w'`, which overwrites any existing file and stores one
observation, named after the input file. To collect several observations in one database, open it yourself
and add each hit table:

```python
import os
from hyperseti.io.hit_db import HitDatabase

db = HitDatabase('survey.hitdb', mode='w')
for fn in filenames:
    hit_browser = find_et(fn, config, gulp_size=2**18)
    db.add_obs(os.path.basename(fn), hit_browser.hit_table, input_filename=fn, config=config)
db.close()
```

A `HitDatabase` has the following methods:

* `list_obs()`: list the observations in the database.
* `add_obs(obs_id, hit_table, input_filename=None, config=None)`: add an observation.
* `get_obs(obs_id)`: return an observation's hit table as a DataFrame.
* `get_obs_schema(obs_id)`: return a description of each column, from the schema below.
* `get_obs_config(obs_id)`: return the pipeline config used for the observation, if stored.
* `get_obs_metadata(obs_id)`: return metadata about the observation, such as the input file path and hyperseti version.
* `browse_obs(obs_id, data_array=None)`: return a [`HitBrowser`](hit_browser.md) for the observation.

For most analysis, `browse_obs()` is the method you need: it reloads the input data and lets you plot each hit.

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
