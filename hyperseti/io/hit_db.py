"""HDF5 hit database: hit tables from many observations in one file."""
from __future__ import annotations

import getpass
import html
import os
import socket
import sys
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import h5py
import hdf5plugin
import numpy as np
import pandas as pd
import yaml

from ..data_array import DataArray
from ..log import get_logger
from ..version import HYPERSETI_VERSION
from .hit_db_schema import get_col_schema, get_schema
from .load_data import load_data

if TYPE_CHECKING:
    from ..hit_browser import HitBrowser

logger = get_logger('hyperseti.io.hit_db')


def _safe_username() -> str:
    """Return current username without requiring a controlling tty."""
    try:
        return getpass.getuser()
    except Exception:
        return os.environ.get('USER') or os.environ.get('USERNAME') or 'unknown'


def generate_metadata(input_filename: str | None = None, input_filepath: str | None = None,
                      include_user: bool = False) -> dict:
    """Create basic provenance metadata for an observation group.

    Records the Python and hyperseti versions and the creation time (UTC, ISO 8601).
    The username, host name and working directory identify a person and their
    machine, so they are only recorded when ``include_user`` is True.

    Args:
        input_filename (str or None): input file name to record (omitted if None).
        input_filepath (str or None): input file directory to record (omitted if None).
        include_user (bool): also record ``username``, ``host`` and ``workdir``.

    Returns:
        dict: metadata, suitable for HDF5 group attributes.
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


class HitDatabase(object):
    """HDF5-backed database for storing hits from multiple observations.

    HitDatabase provides:
        hit_db.list_obs()        - List all observations within the database file
        hit_db.add_obs()         - Add a new observation to database
        hit_db.remove_obs()      - Delete an observation from database
        hit_db.get_obs()         - Retrieve hit data table as DataFrame
        hit_db.get_obs_schema()  - Retrieve column descriptions from hit_db schema
        hit_db.get_obs_config()  - Retrieve observation pipeline config YAML (or None)
        hit_db.get_obs_metadata()- Retrieve observation metadata dict
        hit_db.summary()         - Summary DataFrame across all observations
        hit_db.to_dataframe()    - Concatenate all observations into one DataFrame
        hit_db.query(expr)       - Query hits across all observations
        hit_db.browse_obs()      - Return a HitBrowser object to browse/plot data
    """

    def __init__(self, filename: str | os.PathLike, mode: str = 'r'):
        """Initialize HitDatabase object.

        Args:
            filename (str or PathLike): Path to database file.
            mode (str): HDF5 open mode ('r', 'r+', 'w', 'w-', 'x', 'a').
        """
        self.filename = os.fspath(filename)
        self.h5 = None
        self.h5 = h5py.File(self.filename, mode=mode)
        if mode in ('w', 'x', 'w-') or (mode == 'a' and 'CLASS' not in self.h5.attrs):
            self.h5.attrs['CLASS'] = 'HYPERSETI_DB'
            self.h5.attrs['VERSION'] = HYPERSETI_VERSION

    def close(self) -> None:
        """Close the underlying HDF5 file if still open."""
        h5 = getattr(self, 'h5', None)
        if h5 is not None:
            try:
                if h5.id.valid:
                    h5.close()
            except Exception:
                pass

    def __del__(self):
        self.close()

    def __enter__(self) -> "HitDatabase":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @property
    def _is_open(self) -> bool:
        """True if the HDF5 file is open."""
        h5 = getattr(self, 'h5', None)
        return bool(h5 is not None and h5.id.valid)

    def __len__(self) -> int:
        if not self._is_open:
            return 0
        return len(self.h5.keys())

    def __contains__(self, obs_id: str) -> bool:
        return self._is_open and obs_id in self.h5

    def __getitem__(self, obs_id: str) -> pd.DataFrame:
        return self.get_obs(obs_id)

    def __repr__(self) -> str:
        if not self._is_open:
            return f"< HitDatabase: {self.filename} (closed) >"
        return f"< HitDatabase: {self.filename} N_obs: {len(self)} >"

    def _repr_html_(self) -> str:
        """HTML summary table for Jupyter."""
        fn = html.escape(self.filename)
        if not self._is_open:
            return f"<div><strong>HitDatabase</strong>: <code>{fn}</code> (closed)</div>"
        df = self.summary()
        header = f"<div><strong>HitDatabase</strong>: <code>{fn}</code> ({len(self)} observations)</div>"
        if len(df) == 0:
            return header + "<div><em>Empty database</em></div>"
        return header + df._repr_html_()

    def list_obs(self) -> list[str]:
        """List all observations in the file.

        Returns:
            list[str]: observation IDs (HDF5 group names).
        """
        return list(self.h5.keys())

    def add_obs(self, obs_id: str, hit_table: pd.DataFrame, input_filename: str | os.PathLike | None = None,
                config: dict | None = None, overwrite: bool = False, compression: str | None = 'lzf',
                store_path: bool = True, include_user: bool = False) -> None:
        """Add an observation hit table to the database.

        Each column is stored as one dataset, with the dtype, description and units from
        the hit_db schema where the column is known; other string columns are stored as
        UTF-8. Provenance from generate_metadata() is stored as group attributes:
        software versions and creation time, plus the input file name and (with
        ``store_path``) its absolute directory, which browse_obs() uses to reload the data.
        Nothing that identifies the user or host is stored unless ``include_user`` is True.

        Args:
            obs_id (str): Unique name for observation (e.g. input filterbank filename).
            hit_table (pd.DataFrame): Hit DataFrame to store.
            input_filename (str or PathLike): Path to original data file.
            config (dict): Pipeline config dict stored as YAML in group attrs.
            overwrite (bool): If True, replace an existing obs_id instead of raising.
            compression (str or None): HDF5 dataset compression for numeric columns.
            store_path (bool): record the input file's absolute directory as
                ``input_filepath``. Set False when sharing a database outside your own
                systems (the path can contain a username); browse_obs() then needs
                ``data_dir`` or ``data_array``.
            include_user (bool): record the username, host name and working directory.

        Raises:
            ValueError: if obs_id already exists and overwrite is False.
        """
        if obs_id in self.h5:
            if overwrite:
                del self.h5[obs_id]
            else:
                raise ValueError(
                    f"Observation '{obs_id}' already exists in {self.filename}. "
                    "Pass overwrite=True to replace it."
                )

        obs_group = self.h5.create_group(obs_id)
        n_rows = len(hit_table)
        for key in hit_table.columns:
            try:
                col_md = get_col_schema(key)
            except KeyError:
                logger.warning(f"Column ID {key} not in schema.")
                col_md = {'dtype': None}

            col_data = hit_table[key]
            target_dtype = col_md['dtype']
            is_str_col = target_dtype in ('str', 'string', 'utf-8') or (
                target_dtype is None and (pd.api.types.is_string_dtype(col_data) or col_data.dtype == object)
            )
            if is_str_col:
                target_dtype = h5py.string_dtype(encoding='utf-8')
                col_data = col_data.fillna('').astype(str).to_numpy(dtype=object)

            dset_kwargs = {'dtype': target_dtype}
            if compression and n_rows > 0 and not is_str_col:
                dset_kwargs['compression'] = compression

            dset = obs_group.create_dataset(key, data=col_data, **dset_kwargs)

            for md_key in ('description', 'units'):
                if col_md.get(md_key):
                    dset.attrs[md_key] = col_md[md_key]

        for key, val in generate_metadata(include_user=include_user).items():
            obs_group.attrs[key] = val

        if config is not None:
            obs_group.attrs['pipeline_config'] = yaml.safe_dump(config, sort_keys=False)

        if input_filename is not None:
            abs_path = os.path.abspath(os.fspath(input_filename))
            if store_path:
                obs_group.attrs['input_filepath'] = os.path.dirname(abs_path)
            obs_group.attrs['input_filename'] = os.path.basename(abs_path)

    def remove_obs(self, obs_id: str) -> None:
        """Delete an observation group from the database.

        Args:
            obs_id (str): observation to delete.

        Raises:
            KeyError: if obs_id is not in the database.
        """
        if obs_id not in self.h5:
            raise KeyError(f"Observation '{obs_id}' not found in {self.filename}")
        del self.h5[obs_id]

    def get_obs(self, obs_id: str) -> pd.DataFrame:
        """Retrieve a hit DataFrame for obs_id from the HDF5 database.

        Schema columns come first, in schema order, then any other stored columns.
        Byte strings are decoded as UTF-8.

        Args:
            obs_id (str): observation to read.

        Returns:
            pd.DataFrame: the hit table.
        """
        obs_group = self.h5[obs_id]
        obs_dict = {}
        schema = get_schema()

        obs_keys = list(obs_group.keys())
        schema_keys = list(schema.keys())
        for key in schema_keys:
            if key in obs_keys:
                obs_keys.pop(obs_keys.index(key))
                obs_dict[key] = obs_group[key][:]
        for key in obs_keys:
            try:
                get_col_schema(key)
            except KeyError:
                logger.warning(f"Obs key {key} is not in schema, attempting to load anyway")
            obs_dict[key] = obs_group[key][:]

        for key, arr in obs_dict.items():
            if isinstance(arr, np.ndarray) and (arr.dtype == object or arr.dtype.kind == 'S'):
                obs_dict[key] = [
                    v.decode('utf-8', errors='replace') if isinstance(v, (bytes, np.bytes_)) else v
                    for v in arr
                ]

        return pd.DataFrame(obs_dict)

    def get_obs_metadata(self, obs_id: str) -> dict:
        """Retrieve metadata attributes dictionary for obs_id.

        Args:
            obs_id (str): observation to read.

        Returns:
            dict: the group's HDF5 attributes (provenance, input file, pipeline config YAML).
        """
        return dict(self.h5[obs_id].attrs.items())

    def get_obs_schema(self, obs_id: str) -> dict:
        """Retrieve stored dataset attributes and dtypes for obs_id.

        Args:
            obs_id (str): observation to read.

        Returns:
            dict: {column: {'description': ..., 'units': ..., 'dtype': np.dtype}}, with the
            attributes stored on each column's dataset.
        """
        d = {}
        for dset_name, dset in self.h5[obs_id].items():
            d[dset_name] = dict(dset.attrs)
            d[dset_name]['dtype'] = dset.dtype
        return d

    def get_obs_config(self, obs_id: str) -> dict | None:
        """Retrieve pipeline config dict for obs_id, or None if not stored.

        Args:
            obs_id (str): observation to read.

        Configs stored by older hyperseti versions are migrated to the current layout
        (without deprecation warnings, since the stored copy cannot be edited).

        Returns:
            dict or None: the pipeline config parsed from YAML, or None if not stored.
        """
        attrs = self.h5[obs_id].attrs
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
            grp = self.h5[obs_id]
            n_hits = len(grp['snr']) if 'snr' in grp else (
                len(next(iter(grp.values()))) if len(grp) > 0 else 0
            )
            if n_hits > 0 and 'snr' in grp:
                snr_vals = grp['snr'][:]
                max_snr = float(np.nanmax(snr_vals)) if np.any(np.isfinite(snr_vals)) else np.nan
            else:
                max_snr = np.nan
            if n_hits > 0 and 'f_start' in grp:
                freqs = grp['f_start'][:]
                if np.any(np.isfinite(freqs)):
                    min_f, max_f = float(np.nanmin(freqs)), float(np.nanmax(freqs))
                else:
                    min_f, max_f = np.nan, np.nan
            else:
                min_f, max_f = np.nan, np.nan
            rows.append({
                'obs_id': obs_id,
                'n_hits': n_hits,
                'max_snr': max_snr,
                'min_freq_mhz': min_f,
                'max_freq_mhz': max_f,
                'input_filename': grp.attrs.get('input_filename', ''),
                'created_at': grp.attrs.get('created_at', ''),
            })
        return pd.DataFrame(rows, columns=cols)

    def to_dataframe(self, obs_ids: list[str] | None = None) -> pd.DataFrame:
        """Concatenate hit tables across observations, adding an 'obs_id' column.

        Also available as ``get_all_obs``.

        Args:
            obs_ids (list[str] or None): observations to include (None: all).

        Returns:
            pd.DataFrame: all hits, with obs_id as the first column (empty if no observations).
        """
        ids = self.list_obs() if obs_ids is None else list(obs_ids)
        dfs = []
        for obs_id in ids:
            df = self.get_obs(obs_id)
            df.insert(0, 'obs_id', obs_id)
            dfs.append(df)
        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)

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
                dirs.append(md['input_filepath'])
            for d in dirs:
                candidate = os.path.join(d, md['input_filename'])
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
