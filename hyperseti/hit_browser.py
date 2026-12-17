from __future__ import annotations  # Treat type hints as strings to avoid circular import

import html
import os
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy import units as u

from hyperseti.data_array import DataArray
from hyperseti.dimension_scale import ArrayBasedDimensionScale
from hyperseti.gpu import HAS_CUPY, as_gpu, to_numpy
from hyperseti.log import get_logger
from hyperseti.plotting import imshow_dedopp, imshow_waterfall, overlay_hits
from hyperseti.screening import describe_flags

logger = get_logger('hyperseti.hit_browser')


def _dedoppler_stamp_cpu(hit_darr: DataArray, max_dd: float, kernel: str = 'dedoppler'):
    """Lightweight NumPy dedoppler for postage-stamp cutouts on CPU-only machines."""
    obs_len = float(hit_darr.time.elapsed.to('s').value)
    delta_dd = float(hit_darr.frequency.step.to('Hz').value) / obs_len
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
    n_dopp = len(dd_shifts)
    dedopp = np.empty((n_dopp, n_beam, n_chan), dtype='float32')
    compute_sk = (kernel == 'ddsk')
    dedopp_sk = np.empty((n_dopp, n_beam, n_chan), dtype='float32') if compute_sk else None

    if compute_sk:
        samps_per_sec = abs((1.0 / hit_darr.frequency.step).to('s').value) / 2.0
        n_acc = int(hit_darr.time.step.to('s').value / samps_per_sec)
        sk_scale = (n_acc * n_time + 1.0) / (n_time - 1.0) if n_time > 1 else np.nan

    t = np.arange(n_time, dtype='int64')[:, None]
    f = np.arange(n_chan, dtype='int64')[None, :]
    inv_sqrt_t = np.float32(1.0 / np.sqrt(n_time))

    for d_idx, shift in enumerate(dd_shifts):
        # Offset round(|shift| * t / n_time), half away from zero, as in the dedoppler kernel
        chan = f + int(np.sign(shift)) * ((abs(int(shift)) * t + n_time // 2) // n_time)
        valid = (chan >= 0) & (chan < n_chan)
        chan_c = np.clip(chan, 0, n_chan - 1)
        for b in range(n_beam):
            vals = np.where(valid, data_np[:, b, :][t, chan_c], 0.0)
            s1 = vals.sum(axis=0, dtype='float64')
            dedopp[d_idx, b] = s1.astype('float32') * inv_sqrt_t
            if compute_sk:
                s2 = (vals * vals).sum(axis=0, dtype='float64')
                with np.errstate(divide='ignore', invalid='ignore'):
                    sk = sk_scale * (n_time * (s2 / (s1 * s1)) - 1.0)
                dedopp_sk[d_idx, b] = np.where(s1 != 0, sk, np.nan).astype('float32')

    output_dims = ('drift_rate', 'beam_id', 'frequency')
    output_scales = {
        'drift_rate': ArrayBasedDimensionScale('drift_rate', dd_shifts * delta_dd, 'Hz/s'),
        'beam_id': hit_darr.beam_id,
        'frequency': hit_darr.frequency,
    }
    output_attrs = deepcopy(hit_darr.attrs)
    output_attrs['boxcar_size'] = 1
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
    """Class for browsing, filtering, exporting, and plotting hits.

    HitBrowser provides:
        browser = HitBrowser(data_array, hit_table)
        browser.filter(...) / browser.query(...) - subset hits into a new HitBrowser
        browser.extract_hit()  - extract a hit cutout from data_array
        browser.view_hit()     - plot a hit (waterfall, dedoppler, ddsk, or dual)
        browser.view_hits()    - plot a contact-sheet grid of hits
        browser.to_db() / to_csv() / to_dat() / to_hits() - save/export hits
    """

    def __init__(self, data_array: DataArray, hit_table: pd.DataFrame, config: dict = None):
        """Initialize HitBrowser.

        Args:
            data_array (DataArray): Input DataArray.
            hit_table (pd.DataFrame): DataFrame of hits found by pipeline.
            config (dict): Optional pipeline config that produced hit_table.
        """
        self.data_array = data_array
        self.hit_table = hit_table
        self.config = config

    def close(self):
        """Close the underlying DataArray file handle if open."""
        if self.data_array is not None:
            self.data_array.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __len__(self) -> int:
        return len(self.hit_table)

    def __repr__(self) -> str:
        source = self.data_array.attrs.get('source', 'unknown')
        return f"< HitBrowser: {source} N_hits: {len(self.hit_table)} >"

    def _repr_html_(self) -> str:
        source = html.escape(str(self.data_array.attrs.get('source', 'unknown')))
        header = (
            f"<div><strong>HitBrowser</strong>: <code>{source}</code> "
            f"| <strong>{len(self.hit_table)}</strong> hits</div>"
        )
        if len(self.hit_table) == 0:
            return header + "<div><em>No hits</em></div>"
        return header + self.hit_table.head(10)._repr_html_()

    def head(self, n: int = 5) -> pd.DataFrame:
        """Return the first n rows of hit_table."""
        return self.hit_table.head(n)

    def sort_values(self, by: str = 'snr', ascending: bool = False, **kwargs) -> HitBrowser:
        """Return a new HitBrowser with hit_table sorted."""
        df = self.hit_table.sort_values(by=by, ascending=ascending, **kwargs).reset_index(drop=True)
        return HitBrowser(self.data_array, df, config=self.config)

    def query(self, expr: str) -> HitBrowser:
        """Return a new HitBrowser filtered with a pandas query expression."""
        df = self.hit_table.query(expr).reset_index(drop=True)
        return HitBrowser(self.data_array, df, config=self.config)

    def filter(self, mask_or_fn=None, *, min_snr: float = None, max_snr: float = None,
               min_drift: float = None, max_drift: float = None, abs_min_drift: float = None,
               f_min: float = None, f_max: float = None, screen_pass: bool = None,
               beam_idx: int = None) -> HitBrowser:
        """Return a new HitBrowser filtered by predicate/mask or common hit criteria."""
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
        if f_min is not None:
            mask &= df['f_start'].to_numpy() >= f_min
        if f_max is not None:
            mask &= df['f_start'].to_numpy() <= f_max
        if screen_pass is not None and 'screen_pass' in df.columns:
            mask &= df['screen_pass'].to_numpy(dtype=bool) == bool(screen_pass)
        if beam_idx is not None and 'beam_idx' in df.columns:
            mask &= df['beam_idx'].to_numpy() == beam_idx
        return HitBrowser(self.data_array, df.loc[mask].reset_index(drop=True), config=self.config)

    def _resolve_hit(self, hit_idx) -> pd.Series:
        """Accept either a positional integer index or a pd.Series hit row."""
        if isinstance(hit_idx, pd.Series):
            return hit_idx
        return self.hit_table.iloc[int(hit_idx)]

    def to_db(self, db, obs_id: str, mode: str = 'a', overwrite: bool = False):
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

    def to_csv(self, filename, index: bool = False, **kwargs):
        """Write hit_table to a CSV file."""
        self.hit_table.to_csv(os.fspath(filename), index=index, **kwargs)

    def to_dat(self, filename, max_drift_rate: float = None, extra_columns: bool = False):
        """Write hit_table as a turboSETI-format .dat file."""
        from hyperseti.io.hit_writers import write_dat
        if max_drift_rate is None and self.config is not None:
            max_drift_rate = self.config.get('dedoppler', {}).get('max_dd', None)
        write_dat(
            self.hit_table, os.fspath(filename), self.data_array,
            max_drift_rate=max_drift_rate, extra_columns=extra_columns,
        )

    def to_hits(self, filename, stamp_margin: int = 40, include_data: bool = True):
        """Write hit_table and filterbank stamps as a seticore Cap'n Proto .hits file."""
        from hyperseti.io.hit_writers import write_hits_capnp
        write_hits_capnp(
            self.hit_table, os.fspath(filename), self.data_array,
            stamp_margin=stamp_margin, include_data=include_data,
        )

    def extract_hit(self, hit_idx, padding: int = 128, space: str = 'cpu',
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
        hit = self._resolve_hit(hit_idx)

        t_elapsed = float(self.data_array.time.elapsed.to('s').value)
        f_step = float(self.data_array.frequency.step.to('Hz').value)

        if 'channel_idx' in hit.index and pd.notna(hit['channel_idx']):
            chan_idx = int(hit['channel_idx'])
        else:
            chan_idx = self.data_array.frequency.index(float(hit['f_start']) * u.MHz)

        if 'gulp_channel_idx' in hit.index and pd.notna(hit['gulp_channel_idx']):
            gulp_chan_idx = int(hit['gulp_channel_idx'])
        else:
            gulp_chan_idx = chan_idx

        beam_idx = int(hit['beam_idx']) if ('beam_idx' in hit.index and pd.notna(hit['beam_idx'])) else 0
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
        gulp_chanX = gulp_chan_idx + hi_offset - (raw_chanX - chanX)

        data_sel = self.data_array.sel({'frequency': slice(chan0, chanX)}, space=space)

        if apply_preprocessing:
            mean_key = f'b{beam_idx}_gulp_mean'
            std_key = f'b{beam_idx}_gulp_std'
            if mean_key in hit.index and std_key in hit.index and pd.notna(hit[mean_key]) and pd.notna(hit[std_key]):
                n_poly = int(hit['n_poly']) if ('n_poly' in hit.index and pd.notna(hit['n_poly'])) else 0
                if n_poly >= 1:
                    poly_coeffs = np.array(
                        [float(hit[f'b{beam_idx}_gulp_poly_c{pc_idx}']) for pc_idx in range(n_poly + 1)],
                        dtype='float64',
                    )
                    x = np.arange(gulp_chan0, gulp_chanX, dtype='float64')
                    pfit = np.poly1d(poly_coeffs)(x).astype('float32')
                    if space == 'gpu':
                        pfit = as_gpu(pfit)
                else:
                    pfit = 0.0
                g_mean = np.float32(hit[mean_key])
                g_std = np.float32(hit[std_key])
                if g_std == 0:
                    g_std = np.float32(1.0)
                data_sel.data = (data_sel.data.astype('float32', copy=False) - pfit - g_mean) / g_std
            else:
                logger.warning("Could not read normalization info from hit table")

        return data_sel

    def _overlay_hit(self, hit_idx, ax=None):
        hit = self._resolve_hit(hit_idx)
        overlay_hits(hit, ax=ax)

    def hit_summary(self, hit_idx) -> pd.DataFrame:
        """Return a one-row summary DataFrame for a hit."""
        hit = self._resolve_hit(hit_idx)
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

    def view_hit(self, hit_idx, padding: int = 128, show_summary: bool = True,
                 plot: str = 'waterfall', overlay_hit: bool = False,
                 plot_config: dict = None, ax=None, figsize=None, **kwargs):
        """Plot a hit (postage stamp style).

        Args:
            hit_idx (int or pd.Series): Hit index (iloc) or hit row.
            padding (int): Number of channels to pad around hit.
            show_summary (bool): If True, return hit_summary(hit_idx); else return (fig, ax).
            plot (str): One of 'waterfall', 'dedoppler', 'ddsk', or 'dual'.
            overlay_hit (bool): Overlay hit marker/trajectory on the plot(s).
            plot_config (dict): Optional per-panel kwargs dict, e.g.
                {'waterfall': {'xaxis': 'frequency'}, 'dedoppler': {'show_colorbar': False}}.
            ax (Axes or tuple of 2 Axes): Optional target Matplotlib axes.
            figsize (tuple): Optional figure size when creating a new figure.
            **kwargs: Additional kwargs forwarded to imshow_waterfall / imshow_dedopp.
        """
        if plot not in ('waterfall', 'dedoppler', 'ddsk', 'dual'):
            raise RuntimeError("plot arg not understood, choose waterfall, dedoppler, ddsk, or dual.")

        plot_config = plot_config or {}
        hit = self._resolve_hit(hit_idx)
        beam_id = int(hit['beam_idx']) if ('beam_idx' in hit.index and pd.notna(hit['beam_idx'])) else 0

        obs_len = float(self.data_array.time.elapsed.to('s').value)
        delta_dd = float(self.data_array.frequency.step.to('Hz').value) / obs_len

        if plot in ('dedoppler', 'dual', 'ddsk'):
            N_DD_MIN = 32
            DD_MIN = N_DD_MIN * abs(delta_dd)
            max_dd = max(abs(float(hit['drift_rate'])) * 2.0, DD_MIN)
            n_chan_dedopp = int(abs(max_dd / delta_dd))
            hit_darr = self.extract_hit(hit, padding + n_chan_dedopp, space='cpu')

            if HAS_CUPY:
                from hyperseti.dedoppler import dedoppler
                hit_darr_gpu = DataArray(
                    as_gpu(hit_darr.data), hit_darr.dims, hit_darr.scales, hit_darr.attrs,
                    units=hit_darr.units, slice_info=hit_darr.slice_info, parent_shape=hit_darr.parent_shape,
                )
                if plot == 'ddsk':
                    hit_dedopp, hit_dedopp_sk = dedoppler(hit_darr_gpu, max_dd=max_dd, plan='optimal', kernel='ddsk')
                    hit_dedopp_sk.data = to_numpy(hit_dedopp_sk.data)
                else:
                    hit_dedopp = dedoppler(hit_darr_gpu, max_dd=max_dd, plan='optimal', kernel='dedoppler')
                hit_dedopp.data = to_numpy(hit_dedopp.data)
            else:
                if plot == 'ddsk':
                    hit_dedopp, hit_dedopp_sk = _dedoppler_stamp_cpu(hit_darr, max_dd=max_dd, kernel='ddsk')
                else:
                    hit_dedopp = _dedoppler_stamp_cpu(hit_darr, max_dd=max_dd, kernel='dedoppler')
        else:
            hit_darr = self.extract_hit(hit, padding, space='cpu')

        def _panel_kwargs(key):
            merged = dict(kwargs)
            merged.update(plot_config.get(key, {}))
            merged.setdefault('beam_id', beam_id)
            return merged

        if plot == 'waterfall':
            if ax is None and figsize is not None:
                _, ax = plt.subplots(figsize=figsize)
            fig, panel_ax = imshow_waterfall(hit_darr, ax=ax, **_panel_kwargs('waterfall'))
            if overlay_hit:
                overlay_hits(hit, ax=panel_ax)
            result_axes = panel_ax

        elif plot == 'dedoppler':
            if ax is None and figsize is not None:
                _, ax = plt.subplots(figsize=figsize)
            fig, panel_ax = imshow_dedopp(hit_dedopp, ax=ax, **_panel_kwargs('dedoppler'))
            if overlay_hit:
                overlay_hits(hit, ax=panel_ax)
            result_axes = panel_ax

        elif plot == 'ddsk':
            if ax is None and figsize is not None:
                _, ax = plt.subplots(figsize=figsize)
            fig, panel_ax = imshow_dedopp(hit_dedopp_sk, ax=ax, **_panel_kwargs('ddsk'))
            if overlay_hit:
                overlay_hits(hit, ax=panel_ax)
            result_axes = panel_ax

        elif plot == 'dual':
            if ax is None:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize or (11, 4))
            else:
                ax1, ax2 = ax
                fig = ax1.figure
            imshow_waterfall(hit_darr, ax=ax1, **_panel_kwargs('waterfall'))
            imshow_dedopp(hit_dedopp, ax=ax2, **_panel_kwargs('dedoppler'))
            if overlay_hit:
                overlay_hits(hit, ax=ax1)
                overlay_hits(hit, ax=ax2)
            fig.tight_layout()
            result_axes = (ax1, ax2)

        if show_summary:
            return self.hit_summary(hit)
        return fig, result_axes

    def view_hits(self, indices=None, ncols: int = 3, max_hits: int = 9,
                  padding: int = 128, plot: str = 'waterfall',
                  overlay_hit: bool = True, figsize=None, **kwargs):
        """Plot a contact-sheet grid of hit postage stamps.

        Args:
            indices (iterable of int): Specific hit indices to plot (default: first max_hits).
            ncols (int): Number of columns in the grid.
            max_hits (int): Maximum hits to plot when indices is None.
            padding (int): Frequency channel padding around each hit.
            plot (str): 'waterfall', 'dedoppler', or 'ddsk'.
            overlay_hit (bool): Overlay hit marker/trajectory on each panel.
            figsize (tuple): Figure size.
            **kwargs: Forwarded to view_hit().

        Returns:
            (fig, axes): Matplotlib figure and axes array.
        """
        if plot == 'dual':
            raise ValueError("view_hits supports single-panel modes ('waterfall', 'dedoppler', 'ddsk')")
        if len(self.hit_table) == 0:
            raise ValueError("view_hits: hit_table is empty")

        if indices is None:
            idx_list = list(range(min(len(self.hit_table), max_hits)))
        else:
            idx_list = list(indices)
        if len(idx_list) == 0:
            raise ValueError("view_hits: indices is empty")

        ncols = max(1, min(ncols, len(idx_list)))
        nrows = int(np.ceil(len(idx_list) / ncols))
        if figsize is None:
            figsize = (4.2 * ncols, 3.2 * nrows)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        flat_axes = axes.ravel()

        for panel_i, hit_idx in enumerate(idx_list):
            ax = flat_axes[panel_i]
            hit = self._resolve_hit(hit_idx)
            self.view_hit(
                hit, padding=padding, show_summary=False,
                plot=plot, overlay_hit=overlay_hit, ax=ax, **kwargs,
            )
            ax.set_title(
                f"#{hit_idx} | SNR={float(hit['snr']):.1f} | "
                f"dr={float(hit['drift_rate']):.3f} Hz/s",
                fontsize=9,
            )

        for unused_ax in flat_axes[len(idx_list):]:
            unused_ax.set_visible(False)

        fig.tight_layout()
        return fig, axes

    def interact(self, padding: int = 128, plot: str = 'dual', **kwargs):
        """Launch an interactive ipywidgets hit browser in Jupyter notebooks."""
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError as e:
            raise ImportError("HitBrowser.interact() requires ipywidgets and IPython") from e

        if len(self.hit_table) == 0:
            raise ValueError("Cannot start interactive browser on an empty hit table")

        idx_slider = widgets.IntSlider(value=0, min=0, max=len(self.hit_table) - 1, description='Hit:')
        pad_slider = widgets.IntSlider(value=padding, min=16, max=1024, step=16, description='Padding:')
        mode_dd = widgets.Dropdown(options=['dual', 'waterfall', 'dedoppler', 'ddsk'], value=plot, description='Plot:')
        overlay_cb = widgets.Checkbox(value=True, description='Overlay')
        prev_btn = widgets.Button(description='Prev')
        next_btn = widgets.Button(description='Next')
        out = widgets.Output()

        def _render(*_):
            with out:
                out.clear_output(wait=True)
                summary = self.view_hit(
                    idx_slider.value, padding=pad_slider.value,
                    plot=mode_dd.value, overlay_hit=overlay_cb.value,
                    show_summary=True, **kwargs,
                )
                display(summary)
                plt.show()

        def _on_prev(_):
            if idx_slider.value > 0:
                idx_slider.value -= 1

        def _on_next(_):
            if idx_slider.value < idx_slider.max:
                idx_slider.value += 1

        prev_btn.on_click(_on_prev)
        next_btn.on_click(_on_next)
        for w in (idx_slider, pad_slider, mode_dd, overlay_cb):
            w.observe(_render, names='value')

        controls = widgets.HBox([prev_btn, next_btn, idx_slider, pad_slider, mode_dd, overlay_cb])
        _render()
        return widgets.VBox([controls, out])
