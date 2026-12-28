"""Hit database: hit tables from many observations, stored as Parquet (default) or HDF5.

A hit database keeps one hit table per observation, each with its pipeline config and
provenance (software versions, creation time, input file). Two storage layouts share one
API, ``HitDatabase``:

* **Parquet** (default for new databases): a directory holding a manifest, ``_hitdb.yaml``,
  and one Parquet file per observation in a Hive-partitioned layout,
  ``obs_id=<URI-encoded obs_id>/hits.parquet``. Any Parquet reader (pandas, pyarrow,
  DuckDB, Polars, Spark, R arrow) can read the whole database, with ``obs_id`` as a column.
  Each column carries its description and units from ``hit_db_schema.yml`` as Arrow field
  metadata; the provenance and pipeline config are key-value metadata in each file's footer
  (keys ``hyperseti.<name>``). Files are written to a temporary name and renamed, so readers
  never see a partly written observation.
* **HDF5** (older databases, and new ones whose name ends in ``.h5`` / ``.hdf5``): one file,
  with one group per observation and one dataset per column.

``convert_hit_database()`` (and the ``hyperseti_convert_hitdb`` command) converts between them.
See docs/usage/hit_db.ipynb for the full description of both layouts.
"""
from __future__ import annotations

import getpass
import html
import os
import shutil
import socket
import sys
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote

import h5py
import hdf5plugin  # noqa: F401  (registers HDF5 compression filters)
import numpy as np
import pandas as pd
import yaml

from ..core.data_array import DataArray
from ..utils.log import get_logger
from ..version import HYPERSETI_VERSION
from ._atomic import atomic_write
from .hit_db_schema import get_col_schema, get_schema
from .load_data import load_data

if TYPE_CHECKING:
    from ..hit_browser import HitBrowser

logger = get_logger('hyperseti.io.hit_db')

DB_CLASS = 'HYPERSETI_DB'                 # Format name (HDF5 root attribute CLASS, manifest 'format')
MANIFEST_NAME = '_hitdb.yaml'             # Parquet layout: manifest file in the database directory
PARQUET_LAYOUT_VERSION = 1                # Parquet layout version, in the manifest
PARTITION_KEY = 'obs_id'                  # Parquet layout: Hive partition key
HITS_FILE = 'hits.parquet'                # Parquet layout: file name inside each partition
META_PREFIX = 'hyperseti.'                # Parquet layout: prefix of footer metadata keys
FORMATS = ('parquet', 'hdf5')
_HDF5_EXTENSIONS = ('.h5', '.hdf5')
_STR_DTYPES = ('str', 'string', 'utf-8')
_TMP_GROUP_PREFIX = '.tmp_'               # HDF5 layout: groups still being written


def _safe_username() -> str:
    """Return current username without requiring a controlling tty."""
    try:
        return getpass.getuser()
    except Exception:
        return os.environ.get('USER') or os.environ.get('USERNAME') or 'unknown'


def generate_metadata(input_filename: str | None = None, input_filepath: str | None = None,
                      include_user: bool = False) -> dict:
    """Create basic provenance metadata for an observation.

    Records the Python and hyperseti versions and the creation time (UTC, ISO 8601).
    The username, host name and working directory identify a person and their
    machine, so they are only recorded when ``include_user`` is True.

    Args:
        input_filename (str or None): input file name to record (omitted if None).
        input_filepath (str or None): input file directory to record (omitted if None).
        include_user (bool): also record ``username``, ``host`` and ``workdir``.

    Returns:
        dict: metadata (string values).
    """
    user_dict = {
        'python_version': sys.version,
        'hyperseti_version': HYPERSETI_VERSION,
        'created_at': datetime.now(timezone.utc).isoformat(),
    }
    if include_user:
        user_dict['username'] = _safe_username()
        user_dict['host'] = socket.gethostname()
        user_dict['workdir'] = os.getcwd()
    if input_filename is not None:
        user_dict['input_filename'] = input_filename
    if input_filepath is not None:
        user_dict['input_filepath'] = input_filepath
    return user_dict


def _col_schema(name: str) -> dict:
    """Schema entry for a column, or ``{'dtype': None}`` (with a warning) if it is not in the schema."""
    try:
        return get_col_schema(name)
    except KeyError:
        logger.warning(f"Column ID {name} not in schema.")
        return {'dtype': None}


def _order_columns(df: pd.DataFrame, first: tuple[str, ...] = ()) -> pd.DataFrame:
    """Columns in the order: ``first``, then schema order, then any other columns as stored."""
    schema_keys = list(get_schema().keys())
    cols = [c for c in first if c in df.columns]
    cols += [c for c in schema_keys if c in df.columns and c not in cols]
    cols += [c for c in df.columns if c not in cols]
    return df[cols]


def _is_str_col(target_dtype: str | None, col_data: pd.Series) -> bool:
    return target_dtype in _STR_DTYPES or (
        target_dtype is None and (pd.api.types.is_string_dtype(col_data) or col_data.dtype == object)
    )


def _cast_column(col: pd.Series, target_dtype: str, name: str) -> pd.Series:
    """Cast a column to its schema dtype; integer and bool columns with missing values become nullable."""
    try:
        return _cast_nullable(col, target_dtype)
    except (ValueError, TypeError):
        logger.warning(f"Column {name} cannot be stored as {target_dtype}; keeping {col.dtype}")
        return col


def _cast_nullable(col: pd.Series, target_dtype: str) -> pd.Series:
    """``col.astype``, using pandas' nullable dtypes where NumPy's cannot hold missing values.

    Missing values need this check first: ``astype('bool')`` turns NaN into True.
    """
    if col.isna().any() and (np.dtype(target_dtype).kind in 'ib' or col.dtype == object):
        target_dtype = 'boolean' if target_dtype == 'bool' else target_dtype.capitalize()   # int32 -> Int32
    return col.astype(target_dtype)


# Hit-table attrs stored with each observation (frame of the f_corrected column)
REST_FRAME_ATTRS = ('rest_frame', 'v_corr')


def _attr_str(val: object) -> str:
    """Metadata values are stored as strings (numpy scalars and bytes are converted)."""
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode('utf-8', errors='replace')
    return str(val)


# ------------------------------------------------------------------ HDF5 layout

def _is_hdf5_hit_group(grp: h5py.Group) -> bool:
    """True if ``grp`` holds only 1D column datasets or nested observation groups."""
    for item in grp.values():
        if isinstance(item, h5py.Dataset):
            if item.ndim != 1:
                return False
        elif isinstance(item, h5py.Group):
            if not _is_hdf5_hit_group(item):
                return False
        else:
            return False
    return True


def _is_hdf5_hit_database(h5: h5py.File) -> bool:
    """True if an open HDF5 file is a hit database, or is empty.

    The first databases have no CLASS attribute, so they are recognised by their content:
    only groups (observations, possibly nested for legacy '/' obs_ids), which hold only
    one-dimensional datasets (columns).
    """
    file_class = h5.attrs.get('CLASS')
    if file_class is not None:
        return _attr_str(file_class) == DB_CLASS
    return all(isinstance(obs, h5py.Group) and _is_hdf5_hit_group(obs) for obs in h5.values())


def _hdf5_obs_ids(group: h5py.Group, prefix: str = '') -> list[str]:
    """Observation IDs in an HDF5 database.

    Older versions stored an obs_id containing '/' as nested groups, so groups that hold
    groups are searched too.
    """
    obs_ids = []
    for name, item in group.items():
        if name.startswith(_TMP_GROUP_PREFIX):
            continue
        nested = [sub for sub in item.values() if isinstance(sub, h5py.Group)]
        if nested:
            obs_ids += _hdf5_obs_ids(item, f'{prefix}{name}/')
        if not nested or len(nested) < len(item):
            obs_ids.append(prefix + name)
    return obs_ids


class _HDF5Store:
    """One HDF5 file: a group per observation, a dataset per column, metadata as group attributes."""
    format = 'hdf5'
    default_compression = 'lzf'

    def __init__(self, filename: str, mode: str):
        self.filename = filename
        if mode == 'w' and os.path.exists(filename):
            with h5py.File(filename, mode='r') as existing:     # Check before 'w' empties the file
                self._check_is_hit_database(existing)
        self.h5 = h5py.File(filename, mode=mode)
        try:
            self._check_is_hit_database(self.h5)
        except ValueError:
            self.h5.close()
            raise
        if mode in ('w', 'x', 'w-') or (mode in ('a', 'r+') and 'CLASS' not in self.h5.attrs):
            self.h5.attrs['CLASS'] = DB_CLASS
            self.h5.attrs['VERSION'] = HYPERSETI_VERSION

    def _check_is_hit_database(self, h5: h5py.File) -> None:
        if not _is_hdf5_hit_database(h5):
            raise ValueError(f"{self.filename} is an HDF5 file, but not a hyperseti hit database")

    def close(self) -> None:
        h5 = getattr(self, 'h5', None)
        if h5 is not None:
            try:
                if h5.id.valid:
                    h5.close()
            except Exception:
                pass

    @property
    def is_open(self) -> bool:
        h5 = getattr(self, 'h5', None)
        return bool(h5 is not None and h5.id.valid)

    def list_obs(self) -> list[str]:
        return _hdf5_obs_ids(self.h5)

    def has(self, obs_id: str) -> bool:
        return obs_id in self.h5

    def delete(self, obs_id: str) -> None:
        del self.h5[obs_id]

    def write(self, obs_id: str, hit_table: pd.DataFrame, attrs: dict, compression: str | None) -> None:
        if '/' in obs_id:
            raise ValueError(f"obs_id '{obs_id}' contains '/', which an HDF5 hit database cannot store "
                             "(use a Parquet database, or another obs_id)")
        # Write under a temporary name, so a failure leaves any existing observation as it was
        tmp_id = f'{_TMP_GROUP_PREFIX}{uuid.uuid4().hex}'
        try:
            self._write_group(self.h5.create_group(tmp_id), hit_table, attrs, compression)
            if obs_id in self.h5:
                del self.h5[obs_id]
            self.h5.move(tmp_id, obs_id)
        finally:
            if tmp_id in self.h5:
                del self.h5[tmp_id]

    @staticmethod
    def _write_group(obs_group: h5py.Group, hit_table: pd.DataFrame, attrs: dict,
                     compression: str | None) -> None:
        n_rows = len(hit_table)
        for key in hit_table.columns:
            col_md = _col_schema(key)
            col_data = hit_table[key]
            target_dtype = col_md['dtype']
            is_str = _is_str_col(target_dtype, col_data)
            if is_str:
                target_dtype = h5py.string_dtype(encoding='utf-8')
                col_data = col_data.fillna('').astype(str).to_numpy(dtype=object)
            else:
                if target_dtype is not None:
                    col_data = _cast_column(col_data, target_dtype, key)
                if pd.api.types.is_extension_array_dtype(col_data.dtype):
                    # HDF5 has no missing integers or bools: store nullable extensions as float64 with NaN
                    if col_data.isna().any():
                        if target_dtype is None or np.dtype(target_dtype).kind != 'f':
                            target_dtype = 'float64'
                        col_data = col_data.to_numpy(dtype=target_dtype, na_value=np.nan)
                    else:
                        np_dtype = target_dtype if target_dtype is not None else col_data.dtype.numpy_dtype
                        col_data = col_data.to_numpy(dtype=np_dtype)
                        target_dtype = np_dtype
                elif target_dtype is not None:
                    try:
                        np.asarray(col_data, dtype=target_dtype)
                    except (ValueError, TypeError):
                        target_dtype = None
            dset_kwargs = {'dtype': target_dtype}
            if compression and n_rows > 0 and not is_str:
                dset_kwargs['compression'] = compression
            dset = obs_group.create_dataset(key, data=col_data, **dset_kwargs)
            for md_key in ('description', 'units'):
                if col_md.get(md_key):
                    dset.attrs[md_key] = col_md[md_key]
        for key, val in attrs.items():
            obs_group.attrs[key] = val

    def read(self, obs_id: str, columns: list[str] | None = None) -> pd.DataFrame:
        obs_group = self.h5[obs_id]
        keys = [k for k in obs_group.keys() if columns is None or k in columns]
        if not keys:
            return pd.DataFrame(index=range(self.n_rows(obs_id)))
        obs_dict = {}
        for key in keys:
            try:
                target_dtype = get_col_schema(key)['dtype']
            except KeyError:
                target_dtype = None
                if columns is None:
                    logger.warning(f"Obs key {key} is not in schema, attempting to load anyway")
            arr = obs_group[key][:]
            if isinstance(arr, np.ndarray) and (arr.dtype == object or arr.dtype.kind == 'S'):
                arr = [v.decode('utf-8', errors='replace') if isinstance(v, (bytes, np.bytes_)) else v
                       for v in arr]
            elif target_dtype == 'bool' and arr.dtype.kind == 'f':
                # Bools with missing values are stored as floats: missing is None, as for Parquet
                arr = np.array([None if np.isnan(v) else bool(v) for v in arr], dtype=object)
            obs_dict[key] = arr
        return pd.DataFrame(obs_dict)

    def attrs(self, obs_id: str) -> dict:
        return dict(self.h5[obs_id].attrs.items())

    def col_info(self, obs_id: str) -> dict:
        d = {}
        for dset_name, dset in self.h5[obs_id].items():
            d[dset_name] = dict(dset.attrs)
            d[dset_name]['dtype'] = dset.dtype
        return d

    def n_rows(self, obs_id: str) -> int:
        grp = self.h5[obs_id]
        if 'snr' in grp:
            return len(grp['snr'])
        return len(next(iter(grp.values()))) if len(grp) > 0 else 0

    def read_many(self, obs_ids: list[str], columns: list[str] | None = None) -> pd.DataFrame:
        dfs = []
        for obs_id in obs_ids:
            df = _order_columns(self.read(obs_id, columns))
            df.insert(0, PARTITION_KEY, obs_id)
            dfs.append(df)
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


# ------------------------------------------------------------------ Parquet layout

def _manifest() -> dict:
    return {
        'format': DB_CLASS,
        'layout': 'parquet',
        'layout_version': PARQUET_LAYOUT_VERSION,
        'created_with': f'hyperseti {HYPERSETI_VERSION}',
        'observations': f'{PARTITION_KEY}=<URI-encoded obs_id>/{HITS_FILE} (Hive partitioning)',
        'columns': 'hyperseti/io/hit_db_schema.yml; also stored as Arrow field metadata (description, units)',
        'file_metadata': f"footer key-value metadata '{META_PREFIX}<name>': provenance and pipeline_config (YAML)",
    }


def is_parquet_hit_database(path: str | os.PathLike) -> bool:
    """True if ``path`` is a directory holding a Parquet hit database manifest."""
    return os.path.isfile(os.path.join(os.fspath(path), MANIFEST_NAME))


class _ParquetStore:
    """A directory with a manifest and one Hive-partitioned Parquet file per observation."""
    format = 'parquet'
    default_compression = 'zstd'

    def __init__(self, path: str, mode: str):
        import pyarrow  # noqa: F401  (fail early with a clear ImportError)

        self.path = path
        self.writable = mode != 'r'
        self.closed = False
        exists = os.path.exists(path)
        if exists and not os.path.isdir(path):
            raise ValueError(f"{path} is a file, not a Parquet hit database directory")
        is_db = exists and is_parquet_hit_database(path)

        if mode in ('r', 'r+'):
            if not exists:
                raise FileNotFoundError(f"Hit database not found: {path}")
            if not is_db:
                raise ValueError(f"{path} is not a hyperseti hit database (no {MANIFEST_NAME})")
        elif mode in ('x', 'w-'):
            if exists:
                raise FileExistsError(f"{path} already exists")
            self._create()
        elif mode == 'w':
            if exists and not is_db and os.listdir(path):
                raise ValueError(f"Refusing to overwrite {path}: it is not a hyperseti hit database "
                                 f"(no {MANIFEST_NAME})")
            for obs_dir in self._obs_dirs():
                shutil.rmtree(os.path.join(path, obs_dir))
            self._create()
        elif mode == 'a':
            if exists and not is_db and os.listdir(path):
                raise ValueError(f"{path} is a non-empty directory but not a hyperseti hit database "
                                 f"(no {MANIFEST_NAME})")
            if not is_db:
                self._create()
        else:
            raise ValueError(f"Unknown mode '{mode}' (use 'r', 'r+', 'a', 'w', 'w-' or 'x')")

    def _create(self) -> None:
        os.makedirs(self.path, exist_ok=True)
        with open(os.path.join(self.path, MANIFEST_NAME), 'w') as fh:
            fh.write("# hyperseti hit database, Parquet layout: see the hyperseti docs (usage/hit_db)\n")
            yaml.safe_dump(_manifest(), fh, sort_keys=False)

    def close(self) -> None:
        self.closed = True        # Nothing is held open; this marks the object as closed

    @property
    def is_open(self) -> bool:
        return not self.closed

    def _obs_dirs(self) -> list[str]:
        if not os.path.isdir(self.path):
            return []
        prefix = f'{PARTITION_KEY}='
        return sorted(d for d in os.listdir(self.path)
                      if d.startswith(prefix) and os.path.isfile(os.path.join(self.path, d, HITS_FILE)))

    def _dir(self, obs_id: str) -> str:
        return os.path.join(self.path, f'{PARTITION_KEY}={quote(obs_id, safe="")}')

    def _file(self, obs_id: str) -> str:
        return os.path.join(self._dir(obs_id), HITS_FILE)

    def _check_writable(self) -> None:
        if not self.writable:
            raise OSError(f"Hit database {self.path} is open read-only (mode='r')")

    def list_obs(self) -> list[str]:
        n = len(PARTITION_KEY) + 1
        return [unquote(d[n:]) for d in self._obs_dirs()]

    def has(self, obs_id: str) -> bool:
        return os.path.isfile(self._file(obs_id))

    def delete(self, obs_id: str) -> None:
        self._check_writable()
        shutil.rmtree(self._dir(obs_id))

    def write(self, obs_id: str, hit_table: pd.DataFrame, attrs: dict, compression: str | None) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        self._check_writable()
        if not obs_id:
            raise ValueError("obs_id must be a non-empty string")
        # Cast to the schema dtypes, as the HDF5 layout does
        arrays, fields = [], []
        for key in hit_table.columns:
            col_md = _col_schema(key)
            col_data = hit_table[key].reset_index(drop=True)
            target_dtype = col_md['dtype']
            if _is_str_col(target_dtype, col_data):
                arr = pa.array(col_data.fillna('').astype(str).tolist(), type=pa.string())
            else:
                if target_dtype is not None:
                    col_data = _cast_column(col_data, target_dtype, key)
                arr = pa.array(col_data, from_pandas=True)
            field_md = {k.encode(): str(col_md[k]).encode() for k in ('description', 'units') if col_md.get(k)}
            arrays.append(arr)
            fields.append(pa.field(key, arr.type, metadata=field_md or None))
        file_md = {f'{META_PREFIX}{k}'.encode(): _attr_str(v).encode('utf-8') for k, v in attrs.items()}
        file_md[f'{META_PREFIX}obs_id'.encode()] = obs_id.encode('utf-8')
        table = pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=file_md))

        os.makedirs(self._dir(obs_id), exist_ok=True)
        with atomic_write(self._file(obs_id)) as tmp:
            pq.write_table(table, tmp, compression=compression or 'none')

    def _read_table(self, obs_id: str, columns: list[str] | None = None):
        import pyarrow.parquet as pq
        if columns is not None:
            present = set(pq.read_schema(self._file(obs_id)).names)
            columns = [c for c in columns if c in present]
        return pq.read_table(self._file(obs_id), columns=columns).replace_schema_metadata(None)

    def read(self, obs_id: str, columns: list[str] | None = None) -> pd.DataFrame:
        tbl = self._read_table(obs_id, columns)
        if tbl.num_columns == 0:
            return pd.DataFrame(index=range(self.n_rows(obs_id)))
        return tbl.to_pandas()

    def attrs(self, obs_id: str) -> dict:
        import pyarrow.parquet as pq
        md = pq.read_schema(self._file(obs_id)).metadata or {}
        n = len(META_PREFIX)
        return {k.decode()[n:]: v.decode('utf-8', errors='replace') for k, v in md.items()
                if k.decode().startswith(META_PREFIX) and k.decode() != f'{META_PREFIX}obs_id'}

    def col_info(self, obs_id: str) -> dict:
        import pyarrow.parquet as pq
        d = {}
        for field in pq.read_schema(self._file(obs_id)):
            info = {k.decode(): v.decode() for k, v in (field.metadata or {}).items()}
            try:
                info['dtype'] = np.dtype(field.type.to_pandas_dtype())
            except (NotImplementedError, TypeError):
                info['dtype'] = np.dtype(object)
            d[field.name] = info
        return d

    def n_rows(self, obs_id: str) -> int:
        import pyarrow.parquet as pq
        return pq.ParquetFile(self._file(obs_id)).metadata.num_rows

    def read_many(self, obs_ids: list[str], columns: list[str] | None = None) -> pd.DataFrame:
        import pyarrow as pa
        tables = []
        for obs_id in obs_ids:
            tbl = self._read_table(obs_id, columns)
            n_rows = self.n_rows(obs_id) if tbl.num_columns == 0 else tbl.num_rows
            if tbl.num_columns == 0:
                tbl = pa.table({PARTITION_KEY: pa.array([obs_id] * n_rows, pa.string())})
            else:
                tbl = tbl.add_column(0, PARTITION_KEY, pa.array([obs_id] * n_rows, pa.string()))
            tables.append(tbl)
        if not tables:
            return pd.DataFrame()
        # Observations may differ in columns (e.g. ddsk, multi-beam): missing ones become null
        return pa.concat_tables(tables, promote_options='permissive').to_pandas()


def _pick_format(filename: str, format: str) -> str:
    """Storage layout for a path: from what exists there, else from ``format`` / the extension."""
    if format not in ('auto',) + FORMATS:
        raise ValueError(f"Unknown hit database format '{format}' (use 'auto', 'parquet' or 'hdf5')")
    if os.path.isdir(filename):
        found = 'parquet'
    elif os.path.isfile(filename):
        if not h5py.is_hdf5(filename):
            raise ValueError(f"{filename} is neither an HDF5 hit database nor a Parquet hit database directory")
        found = 'hdf5'
    else:
        if format != 'auto':
            return format
        return 'hdf5' if os.path.splitext(filename)[1].lower() in _HDF5_EXTENSIONS else 'parquet'
    if format not in ('auto', found):
        raise ValueError(f"{filename} is an existing {found} hit database, but format='{format}' was requested")
    return found


# ------------------------------------------------------------------ public API

class HitDatabase(object):
    """Database of hit tables from many observations, stored as Parquet (default) or HDF5.

    HitDatabase provides:
        hit_db.list_obs()        - List all observations within the database
        hit_db.add_obs()         - Add a new observation to database
        hit_db.remove_obs()      - Delete an observation from database
        hit_db.get_obs()         - Retrieve hit data table as DataFrame
        hit_db.get_obs_schema()  - Retrieve column descriptions and dtypes
        hit_db.get_obs_config()  - Retrieve observation pipeline config (or None)
        hit_db.get_obs_metadata()- Retrieve observation metadata dict
        hit_db.summary()         - Summary DataFrame across all observations
        hit_db.to_dataframe()    - Concatenate observations into one DataFrame
        hit_db.query(expr)       - Query hits across all observations
        hit_db.browse_obs()      - Return a HitBrowser object to browse/plot data
    """

    def __init__(self, filename: str | os.PathLike, mode: str = 'r', format: str = 'auto'):
        """Open or create a hit database.

        An existing database is opened in its own layout: a directory is a Parquet
        database, a file is an HDF5 one. A new database is Parquet unless ``format``
        says otherwise or the name ends in ``.h5`` / ``.hdf5``.

        Args:
            filename (str or PathLike): Path to the database (a directory for Parquet,
                a file for HDF5).
            mode (str): 'r' (read), 'r+' (read/write, must exist), 'a' (read/write,
                create if missing), 'w' (create, removing any existing observations),
                'w-' or 'x' (create, fail if it exists).
            format (str): 'auto', 'parquet' or 'hdf5' (see above).

        Raises:
            ValueError: If the path holds something that is not a hit database (e.g. an HDF5
                data file), or an existing database in a different layout from ``format``.
            FileNotFoundError: If ``mode`` is 'r' or 'r+' and the database does not exist.
        """
        self.filename = os.fspath(filename)
        self.h5 = None
        self._store = None
        self.format = _pick_format(self.filename, format)
        if self.format == 'hdf5':
            self._store = _HDF5Store(self.filename, mode)
            self.h5 = self._store.h5          # The open h5py.File, for HDF5 databases
        else:
            self._store = _ParquetStore(self.filename, mode)

    def close(self) -> None:
        """Close the database (the HDF5 file, if any)."""
        store = getattr(self, '_store', None)
        if store is not None:
            store.close()

    def __del__(self):
        self.close()

    def __enter__(self) -> "HitDatabase":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @property
    def _is_open(self) -> bool:
        """True if the database is open."""
        store = getattr(self, '_store', None)
        return bool(store is not None and store.is_open)

    def __len__(self) -> int:
        if not self._is_open:
            return 0
        return len(self.list_obs())

    def __contains__(self, obs_id: str) -> bool:
        return self._is_open and self._store.has(obs_id)

    def __getitem__(self, obs_id: str) -> pd.DataFrame:
        return self.get_obs(obs_id)

    def __repr__(self) -> str:
        if not self._is_open:
            return f"< HitDatabase: {self.filename} (closed) >"
        return f"< HitDatabase: {self.filename} ({self.format}) N_obs: {len(self)} >"

    def _repr_html_(self) -> str:
        """HTML summary table for Jupyter."""
        fn = html.escape(self.filename)
        if not self._is_open:
            return f"<div><strong>HitDatabase</strong>: <code>{fn}</code> (closed)</div>"
        df = self.summary()
        header = (f"<div><strong>HitDatabase</strong>: <code>{fn}</code> ({self.format}, "
                  f"{len(self)} observations)</div>")
        if len(df) == 0:
            return header + "<div><em>Empty database</em></div>"
        return header + df._repr_html_()

    def _check_open(self) -> None:
        if not self._is_open:
            raise ValueError(f"Hit database {self.filename} is closed")

    def _require(self, obs_id: str) -> None:
        self._check_open()
        if not self._store.has(obs_id):
            raise KeyError(f"Observation '{obs_id}' not found in {self.filename}")

    def list_obs(self) -> list[str]:
        """List all observations in the database.

        Returns:
            list[str]: observation IDs.

        Raises:
            ValueError: if the database is closed.
        """
        self._check_open()
        return self._store.list_obs()

    def add_obs(self, obs_id: str, hit_table: pd.DataFrame, input_filename: str | os.PathLike | None = None,
                config: dict | None = None, overwrite: bool = False, compression: str | None = 'auto',
                store_path: bool = True, include_user: bool = False) -> None:
        """Add an observation hit table to the database.

        Columns are stored with the dtype, description and units from the hit_db schema
        where the column is known; other string columns are stored as UTF-8. Provenance
        from generate_metadata() is stored with the table: software versions and creation
        time, plus the input file name and (with ``store_path``) its absolute directory,
        which browse_obs() uses to reload the data. Nothing that identifies the user or
        host is stored unless ``include_user`` is True.

        Args:
            obs_id (str): Unique name for observation (e.g. input filterbank filename).
            hit_table (pd.DataFrame): Hit DataFrame to store.
            input_filename (str or PathLike): Path to original data file.
            config (dict): Pipeline config dict, stored as YAML.
            overwrite (bool): If True, replace an existing obs_id instead of raising.
            compression (str or None): Compression codec. ``'auto'`` means ``'zstd'``
                for Parquet and ``'lzf'`` (numeric columns) for HDF5; ``None`` means none.
            store_path (bool): record the input file's absolute directory as
                ``input_filepath``. Set False when sharing a database outside your own
                systems (the path can contain a username); browse_obs() then needs
                ``data_dir`` or ``data_array``.
            include_user (bool): record the username, host name and working directory.

        Raises:
            ValueError: if obs_id already exists and overwrite is False, the database is
                closed, or obs_id contains '/' and the database is HDF5.
        """
        self._check_open()
        if self._store.has(obs_id) and not overwrite:
            raise ValueError(
                f"Observation '{obs_id}' already exists in {self.filename}. "
                "Pass overwrite=True to replace it."
            )
        attrs = generate_metadata(include_user=include_user)
        if config is not None:
            attrs['pipeline_config'] = yaml.safe_dump(config, sort_keys=False)
        # Frame of the f_corrected column (set by find_et / barycentric.add_rest_frame)
        for key in REST_FRAME_ATTRS:
            if key in hit_table.attrs:
                attrs[key] = hit_table.attrs[key]
        if input_filename is not None:
            abs_path = os.path.abspath(os.fspath(input_filename))
            if store_path:
                attrs['input_filepath'] = os.path.dirname(abs_path)
            attrs['input_filename'] = os.path.basename(abs_path)
        if compression == 'auto':
            compression = self._store.default_compression
        elif self.format == 'parquet' and compression == 'lzf':
            compression = 'zstd'          # lzf is an HDF5-only filter
        self._store.write(obs_id, hit_table, attrs, compression)

    def _copy_obs(self, obs_id: str, hit_table: pd.DataFrame, attrs: dict, compression: str | None = 'auto') -> None:
        """Store a hit table with the given metadata unchanged (used to convert databases)."""
        if compression == 'auto':
            compression = self._store.default_compression
        self._store.write(obs_id, hit_table, {k: _attr_str(v) for k, v in attrs.items()}, compression)

    def remove_obs(self, obs_id: str) -> None:
        """Delete an observation from the database.

        Args:
            obs_id (str): observation to delete.

        Raises:
            KeyError: if obs_id is not in the database.
        """
        self._require(obs_id)
        self._store.delete(obs_id)

    def get_obs(self, obs_id: str, columns: list[str] | None = None) -> pd.DataFrame:
        """Retrieve the hit DataFrame for obs_id.

        Schema columns come first, in schema order, then any other stored columns.
        The frame of ``f_corrected`` is restored to ``attrs['rest_frame']`` and
        ``attrs['v_corr']`` (m/s), where stored.

        Args:
            obs_id (str): observation to read.
            columns (list[str] or None): columns to read (None: all). Columns the
                observation does not have are left out.

        Returns:
            pd.DataFrame: the hit table.

        Raises:
            KeyError: if obs_id is not in the database.
        """
        self._require(obs_id)
        df = _order_columns(self._store.read(obs_id, columns)).reset_index(drop=True)
        md = self._store.attrs(obs_id)
        if 'rest_frame' in md:
            df.attrs['rest_frame'] = _attr_str(md['rest_frame'])
        if 'v_corr' in md:
            df.attrs['v_corr'] = float(md['v_corr'])
        return df

    def get_obs_metadata(self, obs_id: str) -> dict:
        """Retrieve the metadata stored with obs_id.

        Args:
            obs_id (str): observation to read.

        Returns:
            dict: provenance (``python_version``, ``hyperseti_version``, ``created_at``),
            input file (``input_filename``, ``input_filepath``) and ``pipeline_config``
            (YAML), where stored.
        """
        self._require(obs_id)
        return self._store.attrs(obs_id)

    def get_obs_schema(self, obs_id: str) -> dict:
        """Retrieve the stored column descriptions, units and dtypes for obs_id.

        Args:
            obs_id (str): observation to read.

        Returns:
            dict: {column: {'description': ..., 'units': ..., 'dtype': np.dtype}}, as
            stored with each column (description and units only for schema columns).
        """
        self._require(obs_id)
        return self._store.col_info(obs_id)

    def get_obs_config(self, obs_id: str) -> dict | None:
        """Retrieve pipeline config dict for obs_id, or None if not stored.

        Configs stored by older hyperseti versions are migrated to the current layout
        (without deprecation warnings, since the stored copy cannot be edited).

        Args:
            obs_id (str): observation to read.

        Returns:
            dict or None: the pipeline config parsed from YAML, or None if not stored.
        """
        attrs = self.get_obs_metadata(obs_id)
        if 'pipeline_config' not in attrs:
            return None
        from ..config import migrate_config
        stored = yaml.safe_load(attrs['pipeline_config'])
        return migrate_config(stored, warn=False) if isinstance(stored, dict) else stored

    def summary(self) -> pd.DataFrame:
        """Return a summary DataFrame with one row per observation.

        Returns:
            pd.DataFrame: columns obs_id, n_hits, max_snr, min_freq_mhz and max_freq_mhz
            (range of f_start), input_filename and created_at.
        """
        cols = [
            'obs_id', 'n_hits', 'max_snr', 'min_freq_mhz',
            'max_freq_mhz', 'input_filename', 'created_at',
        ]
        rows = []
        for obs_id in self.list_obs():
            n_hits = self._store.n_rows(obs_id)
            max_snr, min_f, max_f = np.nan, np.nan, np.nan
            if n_hits > 0:
                df = self._store.read(obs_id, ['snr', 'f_start'])
                if 'snr' in df and np.any(np.isfinite(df['snr'])):
                    max_snr = float(np.nanmax(df['snr']))
                if 'f_start' in df and np.any(np.isfinite(df['f_start'])):
                    min_f, max_f = float(np.nanmin(df['f_start'])), float(np.nanmax(df['f_start']))
            attrs = self._store.attrs(obs_id)
            rows.append({
                'obs_id': obs_id,
                'n_hits': n_hits,
                'max_snr': max_snr,
                'min_freq_mhz': min_f,
                'max_freq_mhz': max_f,
                'input_filename': _attr_str(attrs.get('input_filename', '')),
                'created_at': _attr_str(attrs.get('created_at', '')),
            })
        return pd.DataFrame(rows, columns=cols)

    def to_dataframe(self, obs_ids: list[str] | None = None, columns: list[str] | None = None) -> pd.DataFrame:
        """Concatenate hit tables across observations, adding an 'obs_id' column.

        Also available as ``get_all_obs``. Columns that only some observations have are
        null for the others.

        Args:
            obs_ids (list[str] or None): observations to include (None: all).
            columns (list[str] or None): columns to read (None: all).

        Returns:
            pd.DataFrame: all hits, with obs_id as the first column (empty if no observations).
        """
        ids = self.list_obs() if obs_ids is None else list(obs_ids)
        for obs_id in ids:
            self._require(obs_id)
        df = self._store.read_many(ids, columns)
        if len(df.columns) == 0:
            return df
        return _order_columns(df, first=(PARTITION_KEY,)).reset_index(drop=True)

    get_all_obs = to_dataframe

    def query(self, expr: str, obs_ids: list[str] | None = None) -> pd.DataFrame:
        """Run a pandas query expression across all (or selected) observations.

        Args:
            expr (str): expression for ``pd.DataFrame.query``, e.g. 'snr > 20'.
            obs_ids (list[str] or None): observations to search (None: all).

        Returns:
            pd.DataFrame: matching hits, with an obs_id column and a fresh index.
        """
        df = self.to_dataframe(obs_ids=obs_ids)
        if len(df) == 0:
            return df
        return df.query(expr).reset_index(drop=True)

    def browse_obs(self, obs_id: str, data_array: DataArray | None = None,
                   data_dir: str | os.PathLike | None = None) -> HitBrowser:
        """Return a HitBrowser for obs_id.

        Args:
            obs_id (str): Observation name in the database.
            data_array (DataArray): Optional pre-loaded DataArray to pair with hits.
            data_dir (str or PathLike): Optional directory containing the input file
                                        (useful when files moved from their original host).
                                        It is searched first; the stored input file
                                        directory is tried if the file is not there.

        Returns:
            HitBrowser: the stored hits paired with the data and pipeline config.

        Raises:
            FileNotFoundError: if no data_array is given and the input file cannot be found.
        """
        from ..hit_browser import HitBrowser

        md = self.get_obs_metadata(obs_id)
        hit_table = self.get_obs(obs_id)
        config = self.get_obs_config(obs_id)

        if isinstance(data_array, DataArray):
            return HitBrowser(data_array, hit_table, config=config, _owns_data=False)

        # Look in data_dir first (files moved or copied), then the directory stored at
        # add_obs() time; the first candidate that exists wins.
        fn = None
        if 'input_filename' in md:
            dirs = []
            if data_dir is not None:
                dirs.append(os.fspath(data_dir))
            if md.get('input_filepath'):
                dirs.append(_attr_str(md['input_filepath']))
            for d in dirs:
                candidate = os.path.join(d, _attr_str(md['input_filename']))
                if os.path.exists(candidate):
                    fn = candidate
                    break

        if fn is not None:
            ds = load_data(fn)
            return HitBrowser(ds, hit_table, config=config)

        raise FileNotFoundError(
            f"Cannot find original data for '{obs_id}'. "
            "Pass data_array=<DataArray> or data_dir=<path> to browse_obs()."
        )


def convert_hit_database(src: str | os.PathLike, dst: str | os.PathLike, format: str = 'parquet',
                         overwrite_obs: bool = False) -> int:
    """Copy every observation of a hit database into another, e.g. HDF5 to Parquet.

    Hit tables, column dtypes and all stored metadata (provenance, input file, pipeline
    config) are copied unchanged; ``dst`` is created if missing. An HDF5 ``dst`` cannot hold
    a '/' in an observation ID: it is stored as '%2F' (with a warning).

    Args:
        src (str or PathLike): Source hit database (either layout).
        dst (str or PathLike): Destination; must not be the same path as ``src``.
        format (str): Layout of a new ``dst``: 'parquet', 'hdf5' or 'auto' (from the name).
            An existing ``dst`` keeps its own layout and must match unless 'auto'.
        overwrite_obs (bool): Replace observations that ``dst`` already holds (else raise).

    Returns:
        int: Number of observations copied.

    Raises:
        ValueError: If ``src`` and ``dst`` are the same, or an observation exists in
            ``dst`` and ``overwrite_obs`` is False.
    """
    if os.path.abspath(os.fspath(src)) == os.path.abspath(os.fspath(dst)):
        raise ValueError("convert_hit_database: src and dst must differ")
    with HitDatabase(src, mode='r') as sdb, HitDatabase(dst, mode='a', format=format) as ddb:
        dst_ids = {o: o.replace('/', '%2F') if ddb.format == 'hdf5' else o for o in sdb.list_obs()}
        clash = [o for o in dst_ids.values() if o in ddb]
        if clash and not overwrite_obs:
            raise ValueError(f"{dst} already holds {clash[:5]}{'...' if len(clash) > 5 else ''}; "
                             "pass overwrite_obs=True to replace them")
        for obs_id, dst_id in dst_ids.items():
            if dst_id != obs_id:
                logger.warning(f"Observation '{obs_id}' is stored as '{dst_id}' in {dst}")
            ddb._copy_obs(dst_id, sdb.get_obs(obs_id), sdb.get_obs_metadata(obs_id))
    return len(dst_ids)


def cmd_convert(args: list[str] | None = None) -> None:
    """Console entry point ``hyperseti_convert_hitdb``: convert a hit database between layouts."""
    from argparse import ArgumentParser
    p = ArgumentParser(description="Copy a hyperseti hit database into another layout (default: HDF5 to "
                                   "Parquet), keeping every observation's hits and metadata.")
    p.add_argument('src', help="Source hit database (an HDF5 file or a Parquet directory).")
    p.add_argument('dst', help="Destination hit database (created if missing).")
    p.add_argument('--format', choices=('parquet', 'hdf5', 'auto'), default='parquet',
                   help="Layout of a new destination (default: parquet; auto: from the name).")
    p.add_argument('--overwrite-obs', action='store_true',
                   help="Replace observations the destination already holds.")
    a = p.parse_args(args)
    n = convert_hit_database(a.src, a.dst, format=a.format, overwrite_obs=a.overwrite_obs)
    prev_level = logger.level
    try:
        logger.level = min(logger.level, get_logger('find_et').level)
        logger.info(f"Copied {n} observation{'s' if n != 1 else ''} from {a.src} to {a.dst}")
    finally:
        logger.level = prev_level
