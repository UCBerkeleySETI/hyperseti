from __future__ import annotations  # Treat type hints as strings to avoid circular import

import html
import os
from copy import deepcopy
from typing import TYPE_CHECKING, Callable

from hyperseti._lazy import pyplot as plt   # imported on first use
import numpy as np
import pandas as pd
from astropy import units as u

from hyperseti.data_array import DataArray
from hyperseti.dedoppler import calc_delta_dd, drift_offsets
from hyperseti.dimension_scale import ArrayBasedDimensionScale
from hyperseti.filter import apply_boxcar
from hyperseti.gpu import HAS_CUPY, as_gpu, to_numpy
from hyperseti.log import get_logger
from hyperseti.plotting import (
    _channel_origin,
    imshow_dedopp,
    imshow_waterfall,
    overlay_hits,
    plot_hit_summary,
    plot_hits,
)
from hyperseti.rfi import n_accumulations
from hyperseti.screening import describe_flags, screen_hits

logger = get_logger('hyperseti.hit_browser')

if TYPE_CHECKING:
    import ipywidgets
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from hyperseti.io.hit_db import HitDatabase


def _dedoppler_stamp_cpu(hit_darr: DataArray, max_dd: float, kernel: str = 'dedoppler',
                         boxcar_size: int = 1) -> DataArray | tuple[DataArray, DataArray]:
    """Lightweight NumPy dedoppler for postage-stamp cutouts on CPU-only machines.

    Checks every integer drift trial (the 'optimal' plan) out to +-max_dd (Hz/s), and
    returns ``(dedoppler, SK)`` for ``kernel='ddsk'``, else the dedoppler array.
    """
    _, delta_dd = calc_delta_dd(hit_darr)
    n_time, n_beam, n_chan = hit_darr.shape

    abs_dd = abs(delta_dd)
    dd_sign = 1 if delta_dd >= 0 else -1
    n_upper = int(dd_sign * np.floor(max_dd / abs_dd + 1e-9))
    n_lower = int(dd_sign * np.ceil(-max_dd / abs_dd - 1e-9))
    lo, hi = min(n_lower, n_upper), max(n_lower, n_upper)
    dd_shifts = np.arange(lo, hi + 1, dtype='int32')
    if dd_sign < 0:
        dd_shifts = dd_shifts[::-1]

    data_np = to_numpy(hit_darr.data).astype('float32', copy=False)
    if boxcar_size > 1:
        data_np = apply_boxcar(data_np, boxcar_size=int(boxcar_size), axis=2, mode='gaussian')

    n_dopp = len(dd_shifts)
    dedopp = np.empty((n_dopp, n_beam, n_chan), dtype='float32')
    compute_sk = (kernel == 'ddsk')
    dedopp_sk = np.empty((n_dopp, n_beam, n_chan), dtype='float32') if compute_sk else None
    n_acc = n_accumulations(hit_darr) * max(1, int(boxcar_size)) if compute_sk else 1
    min_valid = max(1, (n_time + 1) // 2)

    sk_off = None
    pp = hit_darr.attrs.get('preprocess', None) if compute_sk else None
    if pp is not None and 'level' in pp and 'scale' in pp:
        lvl = to_numpy(pp['level']).astype('float32', copy=False)
        scl = to_numpy(pp['scale']).astype('float32', copy=False)
        with np.errstate(divide='ignore', invalid='ignore'):
            sk_off = np.where(scl != 0, lvl / scl, np.float32(0.0))
        sk_off = np.nan_to_num(sk_off, nan=0.0, posinf=0.0, neginf=0.0)
        if boxcar_size > 1:
            sk_off = apply_boxcar(sk_off, boxcar_size=int(boxcar_size), axis=1, mode='gaussian')

    t = np.arange(n_time, dtype='int64')[:, None]
    f = np.arange(n_chan, dtype='int64')[None, :]

    for d_idx, shift in enumerate(dd_shifts):
        # Same drift-path offsets as the dedoppler kernel
        chan = f + drift_offsets(int(shift), t, n_time)
        valid = (chan >= 0) & (chan < n_chan)
        chan_c = np.clip(chan, 0, n_chan - 1)
        n_valid = valid.sum(axis=0, dtype='float64')
        denom_sn = np.sqrt(np.maximum(n_valid, 1.0))
        for b in range(n_beam):
            vals = np.where(valid, data_np[:, b, :][t, chan_c], 0.0)
            s1 = vals.sum(axis=0, dtype='float64')
            dedopp[d_idx, b] = np.where(n_valid >= min_valid, s1 / denom_sn, 0.0).astype('float32')
            if compute_sk:
                if sk_off is not None:
                    vals_sk = np.where(valid, data_np[:, b, :][t, chan_c] + sk_off[b, :][chan_c], 0.0)
                    s1_sk = vals_sk.sum(axis=0, dtype='float64')
                    s2 = (vals_sk * vals_sk).sum(axis=0, dtype='float64')
                else:
                    s1_sk = s1
                    s2 = (vals * vals).sum(axis=0, dtype='float64')
                with np.errstate(divide='ignore', invalid='ignore'):
                    sk_scale = np.where(n_valid > 1.0, (n_acc * n_valid + 1.0) / (n_valid - 1.0), np.nan)
                    sk = sk_scale * (n_valid * (s2 / (s1_sk * s1_sk)) - 1.0)
                dedopp_sk[d_idx, b] = np.where((n_valid > 1.0) & (s1_sk != 0), sk, np.nan).astype('float32')

    output_dims = ('drift_rate', 'beam_id', 'frequency')
    output_scales = {
        'drift_rate': ArrayBasedDimensionScale('drift_rate', dd_shifts * delta_dd, 'Hz/s'),
        'beam_id': hit_darr.beam_id,
        'frequency': hit_darr.frequency,
    }
    output_attrs = deepcopy(hit_darr.attrs)
    output_attrs['boxcar_size'] = int(boxcar_size)
    output_attrs['n_integration'] = n_time
    output_attrs['integration_time'] = hit_darr.time.elapsed
    output_attrs['time_start'] = hit_darr.time.time_start

    dd_arr = DataArray(
        dedopp, output_dims, output_scales, output_attrs,
        units=hit_darr.units, slice_info=hit_darr.slice_info, parent_shape=hit_darr.parent_shape,
    )
    if compute_sk:
        sk_arr = DataArray(
            dedopp_sk, output_dims, output_scales, output_attrs,
            units=hit_darr.units, slice_info=hit_darr.slice_info, parent_shape=hit_darr.parent_shape,
        )
        return dd_arr, sk_arr
    return dd_arr


class HitBrowser(object):
    """Class for browsing, filtering, screening, exporting, and plotting hits.

    HitBrowser provides:
        browser = HitBrowser(data_array, hit_table)
        browser.summary()         - observation and hit-table summary
        browser.filter(...)       - subset hits into a derived HitBrowser
        browser.screen(...)       - apply telescope RFI screening rules
        browser.extract_hit()     - extract a hit cutout from data_array
        browser.view_hit()        - plot a hit (waterfall, dedoppler, ddsk, dual, or triple)
        browser.view_hits()       - plot a contact-sheet grid of hits
        browser.plot_summary()    - 2x2 diagnostic summary of the full hit table
        browser.to_db() / to_csv() / to_dat() / to_hits() - save/export hits
    """

    def __init__(self, data_array: DataArray, hit_table: pd.DataFrame,
                 config: dict | None = None, _owns_data: bool = True):
        """Initialize HitBrowser.

        Args:
            data_array (DataArray): Input DataArray.
            hit_table (pd.DataFrame): DataFrame of hits found by pipeline.
            config (dict): Optional pipeline config that produced hit_table.
            _owns_data (bool): Internal flag tracking whether ``close()`` should close
                ``data_array`` (False for derived browsers from ``filter``/``query``).
        """
        self.data_array = data_array
        self.hit_table = hit_table
        self.config = config
        self._owns_data = bool(_owns_data)

    def close(self, force: bool = False) -> None:
        """Close the underlying DataArray file handle if owned (or when ``force=True``).

        Args:
            force (bool): Close the DataArray even if this browser was derived from
                another (``filter``, ``query``, slicing) and does not own it.
        """
        if self.data_array is not None and (self._owns_data or force):
            self.data_array.close()

    def __enter__(self) -> HitBrowser:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.hit_table)

    def __getitem__(self, idx: int | slice) -> pd.Series | HitBrowser:
        """Index a single hit row (``hb[0]``) or slice into a derived ``HitBrowser`` (``hb[:5]``)."""
        if isinstance(idx, (int, np.integer)):
            return self.hit_table.iloc[int(idx)]
        sub = self.hit_table.iloc[idx].reset_index(drop=True)
        return HitBrowser(self.data_array, sub, config=self.config, _owns_data=False)

    def __repr__(self) -> str:
        source = self.data_array.attrs.get('source', 'unknown')
        return f"< HitBrowser: {source} N_hits: {len(self.hit_table)} >"

    def _repr_html_(self) -> str:
        source = html.escape(str(self.data_array.attrs.get('source', 'unknown')))
        df = self.hit_table
        extras = []
        if len(df) > 0:
            extras.append(f"S/N [{df['snr'].min():.1f} .. {df['snr'].max():.1f}]")
            extras.append(f"freq [{df['f_start'].min():.4f} .. {df['f_start'].max():.4f}] MHz")
            if 'screen_pass' in df.columns:
                n_pass = int(df['screen_pass'].to_numpy(dtype=bool).sum())
                extras.append(f"screen_pass {n_pass}/{len(df)}")
        extra_str = (" | " + " | ".join(extras)) if extras else ""
        header = (
            f"<div><strong>HitBrowser</strong>: <code>{source}</code> "
            f"| <strong>{len(df)}</strong> hits{extra_str}</div>"
        )
        if len(df) == 0:
            return header + "<div><em>No hits</em></div>"
        return header + df.head(10)._repr_html_()

    def head(self, n: int = 5) -> pd.DataFrame:
        """Return the first n rows of hit_table.

        Args:
            n (int): Number of rows.

        Returns:
            pd.DataFrame: The first n hits.
        """
        return self.hit_table.head(n)

    def tail(self, n: int = 5) -> pd.DataFrame:
        """Return the last n rows of hit_table.

        Args:
            n (int): Number of rows.

        Returns:
            pd.DataFrame: The last n hits.
        """
        return self.hit_table.tail(n)

    def summary(self) -> pd.DataFrame:
        """Return a one-row summary DataFrame of the observation and hit table."""
        df = self.hit_table
        source = self.data_array.attrs.get('source', 'unknown')
        info = {'source': source, 'n_hits': int(len(df))}
        if len(df) > 0:
            info['max_snr'] = round(float(df['snr'].max()), 2)
            info['median_snr'] = round(float(df['snr'].median()), 2)
            info['f_min_mhz'] = round(float(df['f_start'].min()), 6)
            info['f_max_mhz'] = round(float(df['f_start'].max()), 6)
            info['drift_min_hz_s'] = round(float(df['drift_rate'].min()), 4)
            info['drift_max_hz_s'] = round(float(df['drift_rate'].max()), 4)
            if 'coarse_channel' in df.columns:
                cc = df['coarse_channel'].to_numpy()
                valid_cc = cc[cc >= 0]
                info['n_coarse_channels'] = int(np.unique(valid_cc).size) if valid_cc.size else 0
            if 'screen_pass' in df.columns:
                n_pass = int(df['screen_pass'].to_numpy(dtype=bool).sum())
                info['screen_pass'] = f"{n_pass}/{len(df)}"
        return pd.DataFrame([info])

    def sort_values(self, by: str = 'snr', ascending: bool = False, **kwargs) -> HitBrowser:
        """Return a new HitBrowser with hit_table sorted.

        Args:
            by (str): Column (or list of columns) to sort by.
            ascending (bool): Sort ascending (default: descending, strongest first).
            ``**kwargs``: Passed to ``pd.DataFrame.sort_values``.

        Returns:
            HitBrowser: Derived browser (sharing data_array) with a re-indexed hit table.
        """
        df = self.hit_table.sort_values(by=by, ascending=ascending, **kwargs).reset_index(drop=True)
        return HitBrowser(self.data_array, df, config=self.config, _owns_data=False)

    def query(self, expr: str) -> HitBrowser:
        """Return a new HitBrowser filtered with a pandas query expression.

        Args:
            expr (str): Expression for ``pd.DataFrame.query``, e.g. ``'snr > 20'``.

        Returns:
            HitBrowser: Derived browser (sharing data_array) with the matching hits.
        """
        df = self.hit_table.query(expr).reset_index(drop=True)
        return HitBrowser(self.data_array, df, config=self.config, _owns_data=False)

    def screen(self, rules: dict | str | os.PathLike | list = 'gbt_seticore2',
               telescope: str | int | None = None, drop: bool = False,
               reject_nan: bool = True) -> HitBrowser:
        """Apply screening rules to ``hit_table`` and return a derived ``HitBrowser``.

        Args:
            rules (dict, str, PathLike or list): Rule set, YAML path, bundled rule-set
                name, or a list of these (see ``hyperseti.screening.screen_hits``).
            telescope (str or int): Telescope for telescope-specific rules. ``None``
                means ``data_array.attrs['telescope_id']``, if present.
            drop (bool): Keep only hits that pass.
            reject_nan (bool): Fail checks whose input value is NaN.

        Returns:
            HitBrowser: Derived browser whose hit table has ``screen_pass`` and
            ``screen_flags`` columns.
        """
        if telescope is None:
            telescope = self.data_array.attrs.get('telescope_id', None)
        df = screen_hits(self.hit_table, rules, telescope=telescope, drop=drop, reject_nan=reject_nan)
        return HitBrowser(self.data_array, df.reset_index(drop=True), config=self.config, _owns_data=False)

    def filter(self, mask_or_fn: np.ndarray | pd.Series | Callable[[pd.DataFrame], np.ndarray] | None = None,
               *, min_snr: float | None = None, max_snr: float | None = None,
               min_drift: float | None = None, max_drift: float | None = None,
               abs_min_drift: float | None = None, abs_max_drift: float | None = None,
               f_min: float | None = None, f_max: float | None = None, screen_pass: bool | None = None,
               beam_idx: int | None = None, coarse_channel: int | None = None,
               max_hit_sk: float | None = None, max_ddsk: float | None = None,
               min_boxcar: int | None = None, max_boxcar: int | None = None) -> HitBrowser:
        """Return a new HitBrowser filtered by predicate/mask or common hit criteria.

        All criteria are combined with AND, and bounds are inclusive. ``None`` means no
        cut. Cuts on a column the hit table lacks are skipped (with a warning for
        ``screen_pass``).

        Args:
            mask_or_fn (array or callable): Boolean mask over hits, or a function
                taking the hit table and returning one.
            min_snr (float): Minimum S/N.
            max_snr (float): Maximum S/N.
            min_drift (float): Minimum drift rate (Hz/s, signed).
            max_drift (float): Maximum drift rate (Hz/s, signed).
            abs_min_drift (float): Minimum ``|drift rate|`` (Hz/s).
            abs_max_drift (float): Maximum ``|drift rate|`` (Hz/s).
            f_min (float): Minimum ``f_start`` (MHz).
            f_max (float): Maximum ``f_start`` (MHz).
            screen_pass (bool): Keep hits whose ``screen_pass`` equals this.
            beam_idx (int): Keep hits in this beam.
            coarse_channel (int): Keep hits in this coarse channel.
            max_hit_sk (float): Maximum ``hit_sk``.
            max_ddsk (float): Maximum ``ddsk``.
            min_boxcar (int): Minimum ``boxcar_size`` (channels).
            max_boxcar (int): Maximum ``boxcar_size`` (channels).

        Returns:
            HitBrowser: Derived browser (sharing data_array) with the selected hits.
        """
        df = self.hit_table
        mask = np.ones(len(df), dtype=bool)
        if mask_or_fn is not None:
            m = mask_or_fn(df) if callable(mask_or_fn) else mask_or_fn
            mask &= np.asarray(m, dtype=bool)
        if min_snr is not None:
            mask &= df['snr'].to_numpy() >= min_snr
        if max_snr is not None:
            mask &= df['snr'].to_numpy() <= max_snr
        if min_drift is not None:
            mask &= df['drift_rate'].to_numpy() >= min_drift
        if max_drift is not None:
            mask &= df['drift_rate'].to_numpy() <= max_drift
        if abs_min_drift is not None:
            mask &= np.abs(df['drift_rate'].to_numpy()) >= abs_min_drift
        if abs_max_drift is not None:
            mask &= np.abs(df['drift_rate'].to_numpy()) <= abs_max_drift
        if f_min is not None:
            mask &= df['f_start'].to_numpy() >= f_min
        if f_max is not None:
            mask &= df['f_start'].to_numpy() <= f_max
        if screen_pass is not None:
            if 'screen_pass' in df.columns:
                mask &= df['screen_pass'].to_numpy(dtype=bool) == bool(screen_pass)
            else:
                logger.warning("HitBrowser.filter(screen_pass=...) ignored: 'screen_pass' column absent (call .screen() first)")
        if beam_idx is not None and 'beam_idx' in df.columns:
            mask &= df['beam_idx'].to_numpy() == beam_idx
        if coarse_channel is not None and 'coarse_channel' in df.columns:
            mask &= df['coarse_channel'].to_numpy() == coarse_channel
        if max_hit_sk is not None and 'hit_sk' in df.columns:
            mask &= df['hit_sk'].to_numpy() <= max_hit_sk
        if max_ddsk is not None and 'ddsk' in df.columns:
            mask &= df['ddsk'].to_numpy() <= max_ddsk
        if min_boxcar is not None and 'boxcar_size' in df.columns:
            mask &= df['boxcar_size'].to_numpy() >= min_boxcar
        if max_boxcar is not None and 'boxcar_size' in df.columns:
            mask &= df['boxcar_size'].to_numpy() <= max_boxcar
        return HitBrowser(self.data_array, df.loc[mask].reset_index(drop=True),
                          config=self.config, _owns_data=False)

    def _resolve_hit(self, hit_idx: int | pd.Series) -> tuple[pd.Series, str]:
        """Accept either a positional integer index or a pd.Series hit row, returning (row, label)."""
        if isinstance(hit_idx, pd.Series):
            lbl = str(hit_idx.name) if hit_idx.name is not None else "hit"
            return hit_idx, lbl
        pos = int(hit_idx)
        return self.hit_table.iloc[pos], str(pos)

    def to_db(self, db: HitDatabase | str | os.PathLike, obs_id: str, mode: str = 'a',
              overwrite: bool = False) -> None:
        """Write hits to a HitDatabase (open object or file path).

        Args:
            db (HitDatabase or str or PathLike): HitDatabase instance or output filename.
            obs_id (str): Observation key within HitDatabase.
            mode (str): File mode when opening from a path (default 'a' to append safely).
            overwrite (bool): Replace obs_id if it already exists in the database.
        """
        if isinstance(db, (str, os.PathLike)):
            from hyperseti.io import hit_db  # Avoid circular import
            with hit_db.HitDatabase(db, mode=mode) as hdb:
                hdb.add_obs(
                    obs_id, self.hit_table,
                    input_filename=self.data_array._filename,
                    config=self.config,
                    overwrite=overwrite,
                )
        else:
            db.add_obs(
                obs_id, self.hit_table,
                input_filename=self.data_array._filename,
                config=self.config,
                overwrite=overwrite,
            )

    def to_csv(self, filename: str | os.PathLike, index: bool = False, **kwargs) -> None:
        """Write hit_table to a CSV file.

        Args:
            filename (str or PathLike): Output file.
            index (bool): Write the DataFrame index.
            ``**kwargs``: Passed to ``pd.DataFrame.to_csv``.
        """
        self.hit_table.to_csv(os.fspath(filename), index=index, **kwargs)

    def to_dat(self, filename: str | os.PathLike, max_drift_rate: float | None = None,
               extra_columns: bool = False) -> None:
        """Write hit_table as a turboSETI-format .dat file.

        Args:
            filename (str or PathLike): Output file.
            max_drift_rate (float): Maximum drift rate (Hz/s) for the header. ``None``
                means ``config['dedoppler']['max_dd']``, if a config is attached.
            extra_columns (bool): Append hyperseti-specific columns (see
                ``hyperseti.io.hit_writers.write_dat``).
        """
        from hyperseti.io.hit_writers import write_dat
        if max_drift_rate is None and self.config is not None:
            max_drift_rate = self.config.get('dedoppler', {}).get('max_dd', None)
        write_dat(
            self.hit_table, os.fspath(filename), self.data_array,
            max_drift_rate=max_drift_rate, extra_columns=extra_columns,
        )

    def to_stamps(self, filename: str | os.PathLike, padding: int = 40, normalized: bool = False,
                  all_beams: bool = True) -> None:
        """Write a per-hit cutout ('stamps') HDF5 file; see hyperseti.io.stamps.

        Args:
            filename (str or PathLike): Output file.
            padding (int): Channels to pad around each hit's drift path.
            normalized (bool): Store normalised cutouts (see ``write_stamps``).
            all_beams (bool): Store every beam, not only the hit's beam.
        """
        from hyperseti.io.stamps import write_stamps
        write_stamps(self.hit_table, self.data_array, os.fspath(filename), padding=padding,
                     normalized=normalized, all_beams=all_beams)

    def to_hits(self, filename: str | os.PathLike, stamp_margin: int = 40,
                include_data: bool = True) -> None:
        """Write hit_table and filterbank stamps as a seticore Cap'n Proto .hits file.

        Args:
            filename (str or PathLike): Output file.
            stamp_margin (int): Channels of margin around each hit in its stamp.
            include_data (bool): Include the filterbank stamp data.
        """
        from hyperseti.io.hit_writers import write_hits_capnp
        write_hits_capnp(
            self.hit_table, os.fspath(filename), self.data_array,
            stamp_margin=stamp_margin, include_data=include_data,
        )

    def _hit_channel_window(self, hit: pd.Series, padding: int) -> tuple[int, int, int, int]:
        """Channel range covering a hit's drift path and extent, plus padding.

        Returns:
            (chan0, chanX, gulp_chan0, gulp_chanX): data_array channel range [chan0, chanX)
            clamped to the band, and the same range in the hit's gulp coordinates.
        """
        t_elapsed, _ = calc_delta_dd(self.data_array)   # drift-path length, (N-1) * tsamp
        f_step = float(self.data_array.frequency.step.to('Hz').value)

        if 'channel_idx' in hit.index and pd.notna(hit['channel_idx']):
            chan_idx = int(hit['channel_idx'])
        else:
            chan_idx = self.data_array.frequency.index(float(hit['f_start']) * u.MHz)

        if 'gulp_channel_idx' in hit.index and pd.notna(hit['gulp_channel_idx']):
            gulp_chan_idx = int(hit['gulp_channel_idx'])
        else:
            gulp_chan_idx = chan_idx

        drift_rate = float(hit['drift_rate'])
        n_chan_drift = int(round(drift_rate * t_elapsed / f_step))

        ex_l = int(hit['extent_lower']) if ('extent_lower' in hit.index and pd.notna(hit['extent_lower'])) else 0
        ex_u = int(hit['extent_upper']) if ('extent_upper' in hit.index and pd.notna(hit['extent_upper'])) else 0

        lo_offset = min(0, n_chan_drift) + min(ex_l, 0) - padding
        hi_offset = max(0, n_chan_drift) + max(ex_u, 0) + padding

        raw_chan0 = chan_idx + lo_offset
        raw_chanX = chan_idx + hi_offset
        n_total = self.data_array.shape[2]
        chan0 = max(0, raw_chan0)
        chanX = min(n_total, raw_chanX)
        if chanX <= chan0:
            chanX = min(n_total, chan0 + 1)

        gulp_chan0 = gulp_chan_idx + lo_offset + (chan0 - raw_chan0)
        gulp_chanX = gulp_chan0 + (chanX - chan0)
        return chan0, chanX, gulp_chan0, gulp_chanX

    def extract_hit(self, hit_idx: int | pd.Series, padding: int = 128, space: str = 'cpu',
                    apply_preprocessing: bool = True) -> DataArray:
        """Extract a cutout DataArray around a hit from data_array.

        Args:
            hit_idx (int or pd.Series): Hit positional index (iloc) or hit row.
            padding (int): Number of channels to pad around hit.
            space (str): 'cpu' or 'gpu'.
            apply_preprocessing (bool): Apply normalization/poly fit stored in hit table.

        Returns:
            data_sel (DataArray): Extracted cutout DataArray.
        """
        hit, _ = self._resolve_hit(hit_idx)
        chan0, chanX, gulp_chan0, gulp_chanX = self._hit_channel_window(hit, padding)

        data_sel = self.data_array.sel({'frequency': slice(chan0, chanX)}, space=space)

        if apply_preprocessing:
            beam_idx = int(hit['beam_idx']) if ('beam_idx' in hit.index and pd.notna(hit['beam_idx'])) else 0
            spread_key = f'b{beam_idx}_bp_spread'
            pp_conf = (self.config or {}).get('preprocess', {})
            bp_mode = hit['bandpass'] if ('bandpass' in hit.index and pd.notna(hit['bandpass'])) else pp_conf.get('bandpass', None)
            if (spread_key in hit.index and pd.notna(hit[spread_key])
                    and 'bandpass_window' in hit.index and pd.notna(hit['bandpass_window'])):
                # Same window, centre and spread as the search used for this hit's gulp
                data_sel.data = self._moving_average_cutout(
                    hit, beam_idx, chan0, chanX, chan0 - gulp_chan0, space)
            elif bp_mode == 'moving_average':
                # No stored bandpass statistics (older hit tables): re-normalise the cutout alone
                from hyperseti.normalize import normalize
                data_sel.data = data_sel.data.astype('float32', copy=True)
                data_sel = normalize(
                    data_sel,
                    bandpass='moving_average',
                    bandpass_n_points=pp_conf.get('bandpass_n_points', 10000),
                    bandpass_window=pp_conf.get('bandpass_window', None),
                    noise=pp_conf.get('noise', 'std'),
                )
            else:
                n_poly = int(hit['n_poly']) if ('n_poly' in hit.index and pd.notna(hit['n_poly'])) else 0
                x = np.arange(gulp_chan0, gulp_chanX, dtype='float64')
                if 'gulp_size' in hit.index and pd.notna(hit['gulp_size']) and int(hit['gulp_size']) > 0:
                    x = np.clip(x, 0.0, float(int(hit['gulp_size']) - 1))
                else:
                    x = np.maximum(x, 0.0)

                n_beam = data_sel.shape[1]
                any_beam_norm = False
                data_sel.data = data_sel.data.astype('float32', copy=True)
                for b in range(n_beam):
                    mean_key = f'b{b}_gulp_mean'
                    std_key = f'b{b}_gulp_std'
                    if (mean_key in hit.index and std_key in hit.index
                            and pd.notna(hit[mean_key]) and pd.notna(hit[std_key])):
                        any_beam_norm = True
                        if n_poly >= 1 and all(f'b{b}_gulp_poly_c{pc}' in hit.index for pc in range(n_poly + 1)):
                            poly_coeffs = np.array(
                                [float(hit[f'b{b}_gulp_poly_c{pc_idx}']) for pc_idx in range(n_poly + 1)],
                                dtype='float64',
                            )
                            pfit = np.poly1d(poly_coeffs)(x).astype('float32')
                            if space == 'gpu':
                                pfit = as_gpu(pfit)
                        else:
                            pfit = 0.0
                        g_mean = np.float32(hit[mean_key])
                        g_std = np.float32(hit[std_key])
                        if g_std == 0:
                            g_std = np.float32(1.0)
                        data_sel.data[:, b] = (data_sel.data[:, b] - pfit - g_mean) / g_std
                if not any_beam_norm:
                    logger.warning("Could not read normalization info from hit table")

        return data_sel

    def _moving_average_cutout(self, hit: pd.Series, beam_idx: int, chan0: int, chanX: int,
                               gulp_start: int, space: str):
        """Normalise channels [chan0, chanX) as the pipeline's moving-average bandpass did.

        The bandpass is re-estimated with the same window over the cutout widened by one
        window on each side (clipped to the hit's gulp, whose edges the pipeline's filter
        also saw), then the stored per-gulp centre and spread are applied. This reproduces
        the search's S/N units except for the robust clipping and SK mask, which used
        statistics from the whole gulp.
        """
        from hyperseti.normalize import moving_average_bandpass
        window = int(hit['bandpass_window'])
        gulp_size = int(hit['gulp_size']) if ('gulp_size' in hit.index and pd.notna(hit['gulp_size'])) \
            else self.data_array.shape[2]
        g_lo, g_hi = gulp_start, gulp_start + gulp_size
        w0 = max(chan0 - window, g_lo, 0)
        w1 = min(chanX + window, g_hi, self.data_array.shape[2])
        wide = to_numpy(self.data_array.sel({'frequency': slice(w0, w1)}, space='cpu').data).astype('float32')
        out = np.empty_like(wide)
        for b in range(wide.shape[1]):
            spec = wide[:, b].mean(axis=0)
            bp = moving_average_bandpass(spec, int(min(max(window, 3), len(spec))))
            bp = np.where(bp > 0, bp, np.nanmedian(bp[bp > 0]) if np.any(bp > 0) else 1.0).astype('float32')
            ckey, skey = f'b{b}_bp_centre', f'b{b}_bp_spread'
            if skey not in hit.index or pd.isna(hit[skey]):
                ckey, skey = f'b{beam_idx}_bp_centre', f'b{beam_idx}_bp_spread'
            centre = np.float32(hit[ckey])
            spread = np.float32(hit[skey]) or np.float32(1.0)
            out[:, b] = (wide[:, b] / bp[None, :] - 1.0 - centre) / spread
        out = out[..., chan0 - w0:chanX - w0]
        return as_gpu(out) if space == 'gpu' else out

    def hit_summary(self, hit_idx: int | pd.Series) -> pd.DataFrame:
        """Return a one-row summary DataFrame for a hit.

        Args:
            hit_idx (int or pd.Series): Hit positional index (iloc) or hit row.

        Returns:
            pd.DataFrame: One row of formatted values (S/N, frequency, drift rate, and
            beam, boxcar, SK and screening columns when present).
        """
        hit, _ = self._resolve_hit(hit_idx)
        z = {
            'name': self.data_array.attrs.get('source', 'unknown'),
            'snr': f"{float(hit['snr']):.3f} σ",
            'f_start': f"{float(hit['f_start']):.6f} MHz",
            'drift_rate': f"{float(hit['drift_rate']):.5f} Hz/s",
        }
        for col, fmt in (
            ('beam_idx', lambda v: int(v)),
            ('boxcar_size', lambda v: int(v)),
            ('coarse_channel', lambda v: int(v)),
            ('hit_sk', lambda v: f"{float(v):.3f}"),
            ('blk_sk', lambda v: f"{float(v):.3f}"),
            ('flag_frac', lambda v: f"{float(v):.3f}"),
            ('screen_pass', lambda v: bool(v)),
        ):
            if col in hit.index and pd.notna(hit[col]):
                z[col] = fmt(hit[col])
        if 'screen_flags' in hit.index and pd.notna(hit['screen_flags']):
            flags = int(hit['screen_flags'])
            z['screen_flags'] = ', '.join(describe_flags(flags)) if flags else 'none'

        return pd.DataFrame(list(z.values()), index=list(z.keys()), columns=("",)).T

    def _dedoppler_stamp(self, hit: pd.Series, padding: int, kernel: str, boxcar_size: int | str = 'auto'):
        """Dedoppler a postage stamp around a hit.

        The dedoppler is computed on a stamp widened by the maximum drift, then cropped
        back to the same channels as extract_hit(hit, padding), so it has no edge effects
        and lines up with the waterfall stamp.

        Returns:
            (waterfall, dedopp, dedopp_sk): Cropped DataArrays (dedopp_sk is None unless kernel='ddsk').
        """
        if boxcar_size == 'auto':
            if 'boxcar_size' in hit.index and pd.notna(hit['boxcar_size']):
                boxcar_val = max(1, int(hit['boxcar_size']))
            else:
                boxcar_val = 1
        else:
            boxcar_val = max(1, int(boxcar_size))

        _, delta_dd = calc_delta_dd(self.data_array)   # search drift-grid step

        N_DD_MIN = 32
        max_dd = max(abs(float(hit['drift_rate'])) * 2.0, N_DD_MIN * abs(delta_dd))
        n_chan_dedopp = int(np.ceil(abs(max_dd / delta_dd)))
        wide = self.extract_hit(hit, padding + n_chan_dedopp + boxcar_val, space='cpu')

        dedopp_sk = None
        if HAS_CUPY:
            from hyperseti.dedoppler import dedoppler
            wide_gpu = DataArray(
                as_gpu(wide.data), wide.dims, wide.scales, wide.attrs,
                units=wide.units, slice_info=wide.slice_info, parent_shape=wide.parent_shape,
            )
            if kernel == 'ddsk':
                dedopp, dedopp_sk = dedoppler(
                    wide_gpu, max_dd=max_dd, boxcar_size=boxcar_val, plan='optimal', kernel='ddsk',
                )
                dedopp_sk.data = to_numpy(dedopp_sk.data)
            else:
                dedopp = dedoppler(
                    wide_gpu, max_dd=max_dd, boxcar_size=boxcar_val, plan='optimal', kernel='dedoppler',
                )
            dedopp.data = to_numpy(dedopp.data)
        elif kernel == 'ddsk':
            dedopp, dedopp_sk = _dedoppler_stamp_cpu(wide, max_dd=max_dd, kernel='ddsk', boxcar_size=boxcar_val)
        else:
            dedopp = _dedoppler_stamp_cpu(wide, max_dd=max_dd, kernel='dedoppler', boxcar_size=boxcar_val)

        # Crop everything back to the requested padding window (in global channels)
        chan0, chanX, _, _ = self._hit_channel_window(hit, padding)
        w0 = _channel_origin(wide)
        crop = {'frequency': slice(chan0 - w0, chanX - w0)}
        waterfall = wide.sel(crop)
        dedopp = dedopp.sel(crop) if _channel_origin(dedopp) == w0 else dedopp
        if dedopp_sk is not None and _channel_origin(dedopp_sk) == w0:
            dedopp_sk = dedopp_sk.sel(crop)
        return waterfall, dedopp, dedopp_sk

    def _nearby_hits(self, hit_darr: DataArray, primary_hit: pd.Series) -> pd.DataFrame:
        """Return hits from hit_table that fall inside ``hit_darr``'s frequency span (excluding primary)."""
        if len(self.hit_table) <= 1:
            return self.hit_table.iloc[0:0]
        # f_start is in MHz; the stamp's frequency axis may be in Hz (setigen) or MHz
        freq = hit_darr.frequency
        if getattr(freq, 'units', None) is not None:
            freq = freq.to('MHz')
        f_vals = np.asarray(freq, dtype='float64')
        f_lo, f_hi = float(np.min(f_vals)), float(np.max(f_vals))
        f_col = self.hit_table['f_start'].to_numpy(dtype='float64')
        in_win = (f_col >= f_lo) & (f_col <= f_hi)
        if 'channel_idx' in primary_hit.index and 'channel_idx' in self.hit_table.columns:
            not_self = ~(
                (self.hit_table['channel_idx'] == primary_hit['channel_idx'])
                & (np.isclose(self.hit_table['drift_rate'], primary_hit['drift_rate']))
            )
            in_win &= not_self
        return self.hit_table.loc[in_win]

    def view_hit(self, hit_idx: int | pd.Series, padding: int = 128, show_summary: bool = False,
                 plot: str = 'waterfall', overlay_hit: bool = True,
                 overlay_nearby: bool = False, boxcar_size: int | str = 'auto',
                 plot_config: dict | None = None, ax: Axes | tuple[Axes, ...] | None = None,
                 figsize: tuple[float, float] | None = None,
                 **kwargs) -> tuple[Figure, Axes | tuple[Axes, ...]] | pd.DataFrame:
        """Plot a hit (postage stamp style).

        Args:
            hit_idx (int or pd.Series): Hit positional index (iloc) or hit row.
            padding (int): Number of channels to pad around hit.
            show_summary (bool): If True, return ``hit_summary(hit_idx)`` instead of ``(fig, ax)``.
                Default ``False`` so ``fig, ax = hb.view_hit(0)`` works consistently.
            plot (str): One of ``'waterfall'``, ``'dedoppler'``, ``'ddsk'``, ``'dual'``
                (waterfall + dedoppler), or ``'triple'`` (waterfall + dedoppler + ddsk).
            overlay_hit (bool): Overlay hit marker/trajectory on the plot(s). Default ``True``.
            overlay_nearby (bool): Also overlay any other hits falling inside the stamp window.
            boxcar_size (int or 'auto'): Boxcar width used for stamp dedoppler (``'auto'`` reads
                the hit's ``boxcar_size`` column).
            plot_config (dict): Optional per-panel kwargs dict, e.g.
                ``{'waterfall': {'xaxis': 'channel'}, 'dedoppler': {'show_colorbar': False}}``.
            ax (Axes or tuple of Axes): Optional target Matplotlib axes.
            figsize (tuple): Optional figure size; a new figure is made when this is given.
            ``**kwargs``: Additional kwargs forwarded to imshow_waterfall / imshow_dedopp
                (e.g. ``xaxis``, ``cmap``, ``percentile``, ``log``, ``show_spectrum``).

        Returns:
            (fig, ax) by default (tuple of 2 or 3 axes for ``'dual'`` / ``'triple'``),
            or ``hit_summary`` DataFrame if ``show_summary=True``.

        Raises:
            ValueError: If ``plot`` is unknown, or ``ax`` is not a sequence of the right
                length for ``'dual'`` / ``'triple'``.
        """
        if plot not in ('waterfall', 'dedoppler', 'ddsk', 'dual', 'triple'):
            raise ValueError("plot arg not understood, choose waterfall, dedoppler, ddsk, dual, or triple.")

        plot_config = plot_config or {}
        hit, hit_label = self._resolve_hit(hit_idx)
        beam_id = int(hit['beam_idx']) if ('beam_idx' in hit.index and pd.notna(hit['beam_idx'])) else 0
        default_title = (
            f"#{hit_label} | SNR={float(hit['snr']):.1f} | "
            f"dr={float(hit['drift_rate']):.3f} Hz/s | f={float(hit['f_start']):.6f} MHz"
        )

        if plot == 'waterfall':
            hit_darr = self.extract_hit(hit, padding, space='cpu')
            hit_dedopp = hit_dedopp_sk = None
        else:
            stamp_kernel = 'ddsk' if plot in ('ddsk', 'triple') else 'dedoppler'
            hit_darr, hit_dedopp, hit_dedopp_sk = self._dedoppler_stamp(
                hit, padding, kernel=stamp_kernel, boxcar_size=boxcar_size,
            )

        nearby = self._nearby_hits(hit_darr, hit) if overlay_nearby else None

        def _panel_kwargs(key, default_yaxis=None):
            merged = dict(kwargs)
            merged.update(plot_config.get(key, {}))
            merged.setdefault('beam_id', beam_id)
            merged.setdefault('xaxis', 'frequency')
            if default_yaxis is not None:
                merged.setdefault('yaxis', default_yaxis)
            return merged

        def _draw_overlays(target_ax):
            if nearby is not None and len(nearby):
                overlay_hits(nearby, ax=target_ax, c='cyan', marker='o', linestyle=':', alpha=0.55)
            if overlay_hit:
                overlay_hits(hit, ax=target_ax, show_extent=True)

        made_fig = False
        if plot in ('dual', 'triple'):
            n_panels = 3 if plot == 'triple' else 2
            if ax is None:
                fig, axes_tuple = plt.subplots(1, n_panels, figsize=figsize or (5.4 * n_panels, 4.0))
                axes_tuple = tuple(axes_tuple)
                made_fig = True
            else:
                if not (isinstance(ax, (tuple, list, np.ndarray)) and len(ax) == n_panels):
                    raise ValueError(f"view_hit(plot='{plot}') needs ax= of length {n_panels}")
                axes_tuple = tuple(ax)
                fig = axes_tuple[0].figure

            wf_kw = _panel_kwargs('waterfall', default_yaxis='time_elapsed')
            wf_kw.setdefault('title', default_title)
            imshow_waterfall(hit_darr, ax=axes_tuple[0], **wf_kw)

            dd_kw = _panel_kwargs('dedoppler')
            dd_kw.setdefault('title', 'Dedoppler S/N')
            imshow_dedopp(hit_dedopp, ax=axes_tuple[1], **dd_kw)

            if plot == 'triple':
                sk_kw = _panel_kwargs('ddsk')
                sk_kw.setdefault('title', 'Dedoppler SK')
                imshow_dedopp(hit_dedopp_sk, ax=axes_tuple[2], **sk_kw)

            for panel_ax in axes_tuple:
                _draw_overlays(panel_ax)
            result_axes = axes_tuple
        else:
            if ax is None and figsize is not None:
                _, ax = plt.subplots(figsize=figsize)
                made_fig = True
            if plot == 'waterfall':
                kw = _panel_kwargs('waterfall', default_yaxis='time_elapsed')
                kw.setdefault('title', default_title)
                fig, result_axes = imshow_waterfall(hit_darr, ax=ax, **kw)
            elif plot == 'dedoppler':
                kw = _panel_kwargs('dedoppler')
                kw.setdefault('title', default_title)
                fig, result_axes = imshow_dedopp(hit_dedopp, ax=ax, **kw)
            else:
                kw = _panel_kwargs('ddsk')
                kw.setdefault('title', default_title)
                fig, result_axes = imshow_dedopp(hit_dedopp_sk, ax=ax, **kw)
            _draw_overlays(result_axes)

        if made_fig:
            fig.tight_layout()

        if show_summary:
            return self.hit_summary(hit)
        return fig, result_axes

    def view_hits(self, indices: list[int] | None = None, ncols: int = 3, max_hits: int = 9,
                  padding: int = 128, plot: str = 'waterfall',
                  overlay_hit: bool = True, figsize: tuple[float, float] | None = None,
                  **kwargs) -> tuple[Figure, np.ndarray]:
        """Plot a contact-sheet grid of hit postage stamps.

        Args:
            indices (iterable of int): Specific hit indices to plot (default: first max_hits).
            ncols (int): Number of hits per row.
            max_hits (int): Maximum hits to plot when indices is None.
            padding (int): Frequency channel padding around each hit.
            plot (str): 'waterfall', 'dedoppler', 'ddsk', 'dual', or 'triple'.
            overlay_hit (bool): Overlay hit marker/trajectory on each panel.
            figsize (tuple): Figure size.
            ``**kwargs``: Forwarded to view_hit().

        Returns:
            (fig, axes): Matplotlib figure and axes array (nrows, ncols), or
            (nrows, panels * ncols) for multi-panel plots.

        Raises:
            ValueError: If the hit table or ``indices`` is empty.
        """
        if len(self.hit_table) == 0:
            raise ValueError("view_hits: hit_table is empty")

        if indices is None:
            idx_list = list(range(min(len(self.hit_table), max_hits)))
        else:
            idx_list = list(indices)
        if len(idx_list) == 0:
            raise ValueError("view_hits: indices is empty")

        panels = 3 if plot == 'triple' else (2 if plot == 'dual' else 1)
        ncols = max(1, min(ncols, len(idx_list)))
        nrows = int(np.ceil(len(idx_list) / ncols))
        if figsize is None:
            figsize = (4.2 * ncols * panels, 3.2 * nrows)
        fig, axes = plt.subplots(nrows, ncols * panels, figsize=figsize, squeeze=False)
        hit_axes = axes.reshape(nrows, ncols, panels).reshape(nrows * ncols, panels)

        for panel_i, hit_idx in enumerate(idx_list):
            hit, label = self._resolve_hit(hit_idx)
            target = tuple(hit_axes[panel_i]) if panels > 1 else hit_axes[panel_i, 0]
            self.view_hit(
                hit, padding=padding, show_summary=False,
                plot=plot, overlay_hit=overlay_hit, ax=target, **kwargs,
            )
            hit_axes[panel_i, 0].set_title(
                f"#{label} | SNR={float(hit['snr']):.1f} | "
                f"dr={float(hit['drift_rate']):.3f} Hz/s",
                fontsize=9,
            )

        for unused in hit_axes[len(idx_list):].ravel():
            unused.set_visible(False)

        fig.tight_layout()
        return fig, axes

    def plot_hits(self, **kwargs) -> tuple[Figure, Axes]:
        """Scatter plot of all hits (frequency vs drift rate, coloured by S/N).

        See hyperseti.plotting.plot_hits for arguments. Returns (fig, ax).

        Args:
            ``**kwargs``: Passed to ``hyperseti.plotting.plot_hits``.

        Returns:
            (fig, ax): Matplotlib figure and axes, titled with the source name.
        """
        fig, ax = plot_hits(self.hit_table, **kwargs)
        ax.set_title(str(self.data_array.attrs.get('source', '')), loc='left', fontsize=10)
        return fig, ax

    def plot_summary(self, **kwargs) -> tuple[Figure, np.ndarray]:
        """Plot a 2x2 diagnostic summary dashboard for ``hit_table``.

        Args:
            ``**kwargs``: Passed to ``hyperseti.plotting.plot_hit_summary``; ``title``
                defaults to the source name.

        Returns:
            (fig, axes): Matplotlib figure and 2x2 axes array.
        """
        source = str(self.data_array.attrs.get('source', ''))
        kwargs.setdefault('title', f"Hit Summary: {source}" if source else "Hit Summary")
        return plot_hit_summary(self.hit_table, **kwargs)

    def interact(self, padding: int = 128, plot: str = 'dual', **kwargs) -> ipywidgets.VBox:
        """Launch an interactive ipywidgets hit browser in Jupyter notebooks.

        Shows one hit at a time with controls for hit index, padding, plot type, x-axis,
        overlays and log scaling.

        Args:
            padding (int): Initial channel padding around the hit.
            plot (str): Initial plot type ('dual', 'triple', 'waterfall', 'dedoppler'
                or 'ddsk').
            ``**kwargs``: Forwarded to view_hit(); ``xaxis`` and ``log`` set the initial
                widget values.

        Returns:
            ipywidgets.VBox: The widget, for display in a notebook.

        Raises:
            ImportError: If ipywidgets or IPython is not installed.
            ValueError: If the hit table is empty.
        """
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError as e:
            raise ImportError("HitBrowser.interact() requires ipywidgets and IPython") from e

        if len(self.hit_table) == 0:
            raise ValueError("Cannot start interactive browser on an empty hit table")

        idx_slider = widgets.IntSlider(value=0, min=0, max=len(self.hit_table) - 1, description='Hit:')
        pad_slider = widgets.IntSlider(value=padding, min=16, max=max(1024, padding), step=16,
                                       description='Padding:')
        mode_dd = widgets.Dropdown(
            options=['dual', 'triple', 'waterfall', 'dedoppler', 'ddsk'],
            value=plot, description='Plot:',
        )
        xaxis_dd = widgets.Dropdown(
            options=['frequency', 'channel', 'frequency_mhz'],
            value=kwargs.pop('xaxis', 'frequency'), description='X-axis:',
        )
        overlay_cb = widgets.Checkbox(value=True, description='Overlay')
        nearby_cb = widgets.Checkbox(value=False, description='Nearby hits')
        log_cb = widgets.Checkbox(value=kwargs.pop('log', False), description='Log10')
        prev_btn = widgets.Button(description='Prev')
        next_btn = widgets.Button(description='Next')
        out = widgets.Output()
        state = {'fig': None}

        def _render(*_):
            if state['fig'] is not None:
                plt.close(state['fig'])
                state['fig'] = None
            with out:
                out.clear_output(wait=True)
                fig, _ = self.view_hit(
                    idx_slider.value, padding=pad_slider.value,
                    plot=mode_dd.value, overlay_hit=overlay_cb.value,
                    overlay_nearby=nearby_cb.value, xaxis=xaxis_dd.value,
                    log=log_cb.value, show_summary=False, **kwargs,
                )
                state['fig'] = fig
                display(self.hit_summary(idx_slider.value))
                plt.show()

        def _on_prev(_):
            if idx_slider.value > 0:
                idx_slider.value -= 1

        def _on_next(_):
            if idx_slider.value < idx_slider.max:
                idx_slider.value += 1

        prev_btn.on_click(_on_prev)
        next_btn.on_click(_on_next)
        for w in (idx_slider, pad_slider, mode_dd, xaxis_dd, overlay_cb, nearby_cb, log_cb):
            w.observe(_render, names='value')

        row1 = widgets.HBox([prev_btn, next_btn, idx_slider, pad_slider])
        row2 = widgets.HBox([mode_dd, xaxis_dd, overlay_cb, nearby_cb, log_cb])
        _render()
        return widgets.VBox([row1, row2, out])
