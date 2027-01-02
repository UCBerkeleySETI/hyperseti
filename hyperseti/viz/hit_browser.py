from __future__ import annotations  # Treat type hints as strings to avoid circular import

import html
import operator
import os
from typing import TYPE_CHECKING, Callable

import numpy as np
import pandas as pd
from astropy import units as u

from ..utils.lazy import pyplot as plt   # imported on first use
from ..observation.coarse_channel import gulp_channel_offset
from ..config import none_if_auto
from ..core.data_array import DataArray
from ..utils.drift import calc_delta_dd
from ..processing.dedoppler import dedoppler_cpu
from ..utils.gpu import HAS_CUPY, as_gpu, to_numpy
from ..utils.log import get_logger
from .plotting import bool_column
from ..processing.screening import describe_flags, screen_hits

logger = get_logger('hyperseti.hit_browser')

# plot= options of view_hit(), and how many panels each has
_PLOT_PANELS = {'waterfall': 1, 'dedoppler': 1, 'ddsk': 1, 'dual': 2, 'triple': 3}

if TYPE_CHECKING:
    import ipywidgets
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..io.hit_db import HitDatabase


def _check_plot(plot: str) -> None:
    """Raise ValueError unless plot is a view_hit() plot type."""
    if plot not in _PLOT_PANELS:
        raise ValueError("plot arg not understood, choose waterfall, dedoppler, ddsk, dual, or triple.")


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
        browser.to_db() / to_csv() / to_dat() / to_hits() / to_stamps() - save/export hits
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
                n_pass = int(bool_column(df, 'screen_pass').sum())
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
                n_pass = int(bool_column(df, 'screen_pass').sum())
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
                name, or a list of these (see ``hyperseti.processing.screening.screen_hits``).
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
        cut, and hits with a missing value in a column that is cut on are removed. Cuts on
        a column the hit table lacks are skipped (with a warning for ``screen_pass``).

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
        if screen_pass is not None and 'screen_pass' not in df.columns:
            logger.warning("HitBrowser.filter(screen_pass=...) ignored: 'screen_pass' column absent (call .screen() first)")

        cuts = (
            ('snr', operator.ge, min_snr),
            ('snr', operator.le, max_snr),
            ('drift_rate', operator.ge, min_drift),
            ('drift_rate', operator.le, max_drift),
            ('drift_rate', lambda drift, limit: drift.abs() >= limit, abs_min_drift),
            ('drift_rate', lambda drift, limit: drift.abs() <= limit, abs_max_drift),
            ('f_start', operator.ge, f_min),
            ('f_start', operator.le, f_max),
            ('screen_pass', operator.eq, screen_pass),
            ('beam_idx', operator.eq, beam_idx),
            ('coarse_channel', operator.eq, coarse_channel),
            ('hit_sk', operator.le, max_hit_sk),
            ('ddsk', operator.le, max_ddsk),
            ('boxcar_size', operator.ge, min_boxcar),
            ('boxcar_size', operator.le, max_boxcar),
        )
        for col, compare, limit in cuts:
            column_missing = col not in df.columns and col not in ('snr', 'drift_rate', 'f_start')
            if limit is None or column_missing:
                continue
            mask &= compare(df[col], limit).fillna(False).to_numpy(dtype=bool)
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
            from ..io.hit_db import HitDatabase  # Avoid circular import
            with HitDatabase(db, mode=mode) as open_db:
                self.to_db(open_db, obs_id, overwrite=overwrite)
            return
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
               extra_columns: bool = False, rest_frame: str | None = None) -> None:
        """Write hit_table as a turboSETI-format .dat file.

        Args:
            filename (str or PathLike): Output file.
            max_drift_rate (float): Maximum drift rate (Hz/s) for the header. ``None``
                means ``config['dedoppler']['max_dd']``, if a config is attached.
            extra_columns (bool): Append hyperseti-specific columns (see
                ``hyperseti.io.hit_writers.write_dat``).
            rest_frame (str): 'barycentric', 'lsrk' or 'topocentric' frame for
                Corrected_Frequency. ``None`` means ``config['output']['rest_frame']``
                if a config is attached, else 'barycentric'.
        """
        from ..io.hit_writers import write_dat
        if max_drift_rate is None and self.config is not None:
            max_drift_rate = self.config.get('dedoppler', {}).get('max_dd', None)
        if rest_frame is None:
            rest_frame = ((self.config or {}).get('output') or {}).get('rest_frame', 'barycentric')
        write_dat(
            self.hit_table, os.fspath(filename), self.data_array,
            max_drift_rate=max_drift_rate, extra_columns=extra_columns, rest_frame=rest_frame,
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
        from ..io.stamps import write_stamps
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
        from ..io.hit_writers import write_hits_capnp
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

        origin = gulp_channel_offset(self.data_array)
        if 'channel_idx' in hit.index and pd.notna(hit['channel_idx']):
            chan_idx = int(hit['channel_idx']) - origin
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
        raw_chanX = chan_idx + hi_offset + 1        # exclusive
        n_total = self.data_array.shape[2]
        if n_total == 0:
            return 0, 0, 0, 0
        chan0 = min(max(0, raw_chan0), n_total - 1)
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
        chan0, chanX, gulp_chan0, _ = self._hit_channel_window(hit, padding)

        data_sel = self.data_array.sel({'frequency': slice(chan0, chanX)}, space=space)

        if apply_preprocessing:
            from ..processing.preprocess import normalize
            from ..utils.cutout import normalize_cutout

            from ..config import migrate_config
            # Stored configs may predate the current layout; migrate quietly
            norm_conf = migrate_config(self.config or {}, warn=False).get('preprocess', {}).get('normalize', {})
            bp_conf = norm_conf.get('bandpass', {})
            bp_method = bp_conf.get('method') if bp_conf.get('enabled', True) else None
            bp_mode = hit['bandpass'] if ('bandpass' in hit.index and pd.notna(hit['bandpass'])) else bp_method
            bp_block = bp_conf.get(bp_mode, {}) if isinstance(bp_mode, str) else {}
            norm_arr, pp_dict, norm_method = normalize_cutout(
                to_numpy(data_sel.data), hit, chan0, chanX, gulp_chan0,
                full_data_array=self.data_array, fallback_stamp_stats=False,
            )
            if norm_method != 'none':
                data_sel.data = as_gpu(norm_arr) if space == 'gpu' else norm_arr
                data_sel.attrs['preprocess'] = pp_dict
                data_sel.units = 'S/N'
            elif bp_mode in ('moving_average', 'moving_median'):
                # No stored bandpass statistics (older hit tables): re-normalise the cutout alone
                data_sel.data = data_sel.data.astype('float32', copy=True)
                data_sel = normalize(
                    data_sel,
                    bandpass=bp_mode,
                    bandpass_n_points=bp_block.get('n_points', 10000),
                    bandpass_window=none_if_auto(bp_block.get('window_size')),
                    noise=norm_conf.get('method', 'mad'),
                    bandpass_n_iter=int(bp_block.get('n_iter', 3)),
                    bandpass_clip_sigma=float(bp_block.get('clip_sigma', 5.0)),
                )
                data_sel.units = 'S/N'
            else:
                data_sel.data = data_sel.data.astype('float32', copy=True)
                logger.warning("Could not read normalization info from hit table")

        return data_sel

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
            from ..processing.dedoppler import dedoppler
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
            dedopp, dedopp_sk = dedoppler_cpu(wide, max_dd=max_dd, boxcar_size=boxcar_val, kernel='ddsk', plan='optimal')
        else:
            dedopp = dedoppler_cpu(wide, max_dd=max_dd, boxcar_size=boxcar_val, kernel='dedoppler', plan='optimal')

        # Crop everything back to the requested padding window (in global channels)
        origin = gulp_channel_offset(self.data_array)
        chan0, chanX, _, _ = self._hit_channel_window(hit, padding)
        w0 = gulp_channel_offset(wide)
        crop = {'frequency': slice((origin + chan0) - w0, (origin + chanX) - w0)}
        waterfall = wide.sel(crop)
        dedopp = dedopp.sel(crop) if gulp_channel_offset(dedopp) == w0 else dedopp
        if dedopp_sk is not None and gulp_channel_offset(dedopp_sk) == w0:
            dedopp_sk = dedopp_sk.sel(crop)
        return waterfall, dedopp, dedopp_sk

    def _nearby_hits(self, hit_darr: DataArray, primary_hit: pd.Series) -> pd.DataFrame:
        """Return hits from hit_table that fall inside ``hit_darr``'s frequency span (excluding primary)."""
        if len(self.hit_table) <= 1 or 'f_start' not in self.hit_table.columns:
            return self.hit_table.iloc[0:0]
        # f_start is in MHz; the stamp's frequency axis may be in Hz (setigen) or MHz
        freq = hit_darr.frequency
        if getattr(freq, 'units', None) is not None:
            freq = freq.to('MHz')
        f_vals = np.asarray(freq, dtype='float64')
        f_lo, f_hi = float(np.min(f_vals)), float(np.max(f_vals))
        f_col = self.hit_table['f_start'].to_numpy(dtype='float64')
        in_win = (f_col >= f_lo) & (f_col <= f_hi)
        if 'beam_idx' in primary_hit.index and pd.notna(primary_hit['beam_idx']) and 'beam_idx' in self.hit_table.columns:
            in_win &= self.hit_table['beam_idx'].to_numpy() == int(primary_hit['beam_idx'])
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
            ax (Axes or tuple of Axes): Target Matplotlib axes. ``None`` means the current
                axes for single-panel plots (as for ``plt.plot``: make a new figure, or give
                ``figsize``, to avoid drawing over the previous plot), and a new figure for
                ``'dual'`` / ``'triple'``.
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
        _check_plot(plot)
        from .plotting import imshow_dedopp, imshow_waterfall, overlay_hits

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
        n_panels = _PLOT_PANELS[plot]
        if n_panels > 1:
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
            ValueError: If the hit table or ``indices`` is empty, or ``plot`` is unknown.
        """
        _check_plot(plot)
        if len(self.hit_table) == 0:
            raise ValueError("view_hits: hit_table is empty")
        if ncols <= 0:
            raise ValueError(f"view_hits: ncols must be >= 1, got {ncols}")

        if indices is None:
            idx_list = list(range(min(len(self.hit_table), max_hits)))
        else:
            idx_list = list(indices)
        if len(idx_list) == 0:
            raise ValueError("view_hits: indices is empty")

        panels = _PLOT_PANELS[plot]
        ncols = max(1, min(ncols, len(idx_list)))
        nrows = int(np.ceil(len(idx_list) / ncols))
        if figsize is None:
            figsize = (4.2 * ncols * panels, 3.2 * nrows)
        fig, axes = plt.subplots(nrows, ncols * panels, figsize=figsize, squeeze=False)
        hit_axes = axes.reshape(nrows, ncols, panels).reshape(nrows * ncols, panels)

        try:
            for panel_i, hit_idx in enumerate(idx_list):
                hit, label = self._resolve_hit(hit_idx)
                target = tuple(hit_axes[panel_i]) if panels > 1 else hit_axes[panel_i, 0]
                self.view_hit(
                    hit, padding=padding, show_summary=False,
                    plot=plot, overlay_hit=overlay_hit, ax=target, **kwargs,
                )
                title_ax = getattr(hit_axes[panel_i, 0], '_hyperseti_spectrum_ax', hit_axes[panel_i, 0])
                title_ax.set_title(
                    f"#{label} | SNR={float(hit['snr']):.1f} | "
                    f"dr={float(hit['drift_rate']):.3f} Hz/s",
                    fontsize=9,
                )
        except Exception:
            plt.close(fig)
            raise

        for unused in hit_axes[len(idx_list):].ravel():
            unused.set_visible(False)

        fig.tight_layout()
        return fig, axes

    def plot_hits(self, **kwargs) -> tuple[Figure, Axes]:
        """Scatter plot of all hits (frequency vs drift rate, coloured by S/N).

        See hyperseti.viz.plot_hits for arguments. Returns (fig, ax).

        Args:
            ``**kwargs``: Passed to ``hyperseti.viz.plot_hits``.

        Returns:
            (fig, ax): Matplotlib figure and axes, titled with the source name.
        """
        from .plotting import plot_hits
        fig, ax = plot_hits(self.hit_table, **kwargs)
        ax.set_title(str(self.data_array.attrs.get('source', '')), loc='left', fontsize=10)
        return fig, ax

    def plot_summary(self, **kwargs) -> tuple[Figure, np.ndarray]:
        """Plot a 2x2 diagnostic summary dashboard for ``hit_table``.

        Args:
            ``**kwargs``: Passed to ``hyperseti.viz.plot_hit_summary``; ``title``
                defaults to the source name.

        Returns:
            (fig, axes): Matplotlib figure and 2x2 axes array.
        """
        from .plotting import plot_hit_summary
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
        _check_plot(plot)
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
        overlay_cb = widgets.Checkbox(value=kwargs.pop('overlay_hit', True), description='Overlay')
        nearby_cb = widgets.Checkbox(value=kwargs.pop('overlay_nearby', False), description='Nearby hits')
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
