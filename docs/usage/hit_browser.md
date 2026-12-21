# Investigating hits with HitBrowser

`find_et` returns a `HitBrowser`, which pairs the hit table with the data the hits were found in, so you
can summarize, filter, screen, export, and plot any hit straight after a search—or later on a CPU-only machine. It holds two primary attributes:

* `hit_table`: a Pandas DataFrame of all hits, sorted by decreasing S/N (see [hit table columns](../pipeline/hitsearch.md#hit-table-columns)).
* `data_array`: the `DataArray` of the input file (and optional `config`, if provided or loaded from a `HitDatabase`).

```python
with hyperseti.find_et(voyager_h5, 'wideband', max_dd=5.0, threshold=15.0) as hit_browser:
    print(hit_browser.summary())
    fig, axes = hit_browser.view_hit(0, padding=128, plot='dual', overlay_hit=True)
```

To browse hits that you saved earlier to a [hit database](hit_db.md), call `HitDatabase.browse_obs(obs_id)`,
which returns a `HitBrowser` for that observation. It reloads the data from the file path stored in the
database; if the file has moved to another directory or machine, pass `data_dir='/path/to/data'` or load it
yourself and pass `browse_obs(obs_id, data_array=...)`.

`HitBrowser` supports context management (`with db.browse_obs(...) as hb:`) and `hb.close()` to release
the underlying HDF5 file handle when you are finished. Derived browsers returned by `filter()`, `query()`,
`sort_values()`, `screen()`, or slicing `hb[:5]` do not own the shared `data_array`, so calling `.close()`
on a filtered view will not prematurely close the parent browser's file handle.

## Filtering, screening, and indexing hits

`HitBrowser` exposes immutable helpers that return a new derived `HitBrowser` sharing the same `data_array`:

* `filter(mask_or_fn=None, *, min_snr=None, max_snr=None, min_drift=None, max_drift=None, abs_min_drift=None, abs_max_drift=None, f_min=None, f_max=None, screen_pass=None, beam_idx=None, coarse_channel=None, max_hit_sk=None, max_ddsk=None, min_boxcar=None, max_boxcar=None)`: filter by common criteria or a custom mask/callable.
* `screen(rules='gbt_seticore2', telescope=None, drop=False, reject_nan=True)`: apply telescope RFI rules in-chain.
* `query(expr)`: filter with a Pandas query string (e.g. `hb.query("snr > 25 and abs(drift_rate) > 0.05")`).
* `sort_values(by='snr', ascending=False)`: sort the hit table.
* `hb[0]` / `hb[:5]`: index a single hit row (`pd.Series`) or slice into a derived `HitBrowser`.
* `summary()`, `head(n=5)`, `tail(n=5)`, and `len(hb)`: quick inspection in scripts and notebooks.

```python
candidates = (
    hit_browser
    .screen('gbt_seticore2')
    .filter(min_snr=20, abs_min_drift=0.05, screen_pass=True)
    .sort_values('snr', ascending=False)
)
```

## Plotting hits and summaries

`view_hit(hit_idx, padding=128, show_summary=False, plot='waterfall', overlay_hit=True, overlay_nearby=False, boxcar_size='auto', plot_config=None, ax=None, figsize=None, **kwargs)`
plots the hit in row `hit_idx` of the hit table (counting from 0, as `iloc` does; you can also pass a `pd.Series` row directly).
The plot covers the hit's drift path and signal extent, plus `padding` channels either side, clamped safely at band edges.
The `plot` argument chooses one of five views:

* `'waterfall'`: the frequency-time data (defaults to `xaxis='frequency'`, `yaxis='time_elapsed'`).
* `'dedoppler'`: the dedoppler S/N around the hit.
* `'ddsk'`: the dedoppler spectral kurtosis around the hit.
* `'dual'`: the waterfall and dedoppler plots side by side.
* `'triple'`: waterfall, dedoppler S/N, and dedoppler SK side by side.

All five modes work both **with and without a GPU** (without CuPy, `'dedoppler'` and `'ddsk'` use a pure-NumPy stamp dedopplerer).
With `boxcar_size='auto'` (the default), stamp dedoppler matches the hit's detected `boxcar_size` so wide modulated signals show their full peak.
Set `overlay_nearby=True` to overlay other hits from the table falling inside the same stamp window.
By default (`show_summary=False`), `view_hit` returns `(fig, ax)` (or `(fig, axes)` for `'dual'`/`'triple'`). Pass `show_summary=True` to return the one-row `hit_summary(hit_idx)` DataFrame instead.

To pass options to the underlying `hyperseti.plotting` functions (such as `xaxis='channel'`, `yaxis='timestep'`,
`percentile=(1, 99)`, `log=True`), pass kwargs directly or a per-panel `plot_config` dict:

```python
plot_config = {
    'waterfall': {'xaxis': 'frequency_mhz', 'yaxis': 'time_elapsed', 'percentile': (1, 99)},
    'dedoppler': {'xaxis': 'frequency_mhz', 'show_colorbar': False},
}
fig, (ax_wf, ax_dd) = hit_browser.view_hit(0, plot='dual', plot_config=plot_config)
```

### Observation overview, contact sheets, and interactive browsing

* `plot_hits(**kwargs)`: scatter plot of all hits (`f_start` vs `drift_rate`, colored by `snr`).
* `plot_summary(**kwargs)`: 2x2 diagnostic dashboard (scatter, S/N histogram, drift-rate histogram, SK vs S/N).
* `view_hits(indices=None, ncols=3, max_hits=9, padding=128, plot='waterfall', overlay_hit=True, figsize=None, **kwargs)`: plot a multi-panel grid of hits (`'waterfall'`, `'dedoppler'`, `'ddsk'`, `'dual'`, or `'triple'`).
* `interact(padding=128, plot='dual', **kwargs)`: launch an `ipywidgets` hit inspector inside Jupyter notebooks (requires `ipywidgets`).

## Extracting hit data

`extract_hit(hit_idx, padding=128, space='cpu', apply_preprocessing=True)` returns the cutout around `hit_idx` as a `DataArray`
so you can analyse a hit directly. Use `space='gpu'` to keep the cutout as a CuPy array when a GPU is available.

With `apply_preprocessing=True`, the cutout is normalized into `S/N` units (and populates `attrs['preprocess']` for CPU/GPU DDSK cutout inspection) using the per-gulp normalization metadata stored in the hit table:

* for polynomial / raw searches: per-beam gulp centre/spread (`b{beam_idx}_gulp_mean`, `b{beam_idx}_gulp_std`) and polynomial coefficients (`b{beam_idx}_gulp_poly_c*`);
* for moving-median and moving-average bandpass searches: `bandpass_window`, `b{beam_idx}_bp_centre`, and `b{beam_idx}_bp_spread`, re-estimating the moving bandpass over the cutout widened by one window inside the hit's gulp.

## Saving and exporting hits

* `to_db(db, obs_id, mode='a', overwrite=False)`: write hits to an open `HitDatabase` or file path (appends by default rather than overwriting existing observations).
* `to_csv(filename)`: write the hit table to CSV.
* `to_dat(filename, max_drift_rate=None, extra_columns=False)`: export to turboSETI `.dat` format.
* `to_hits(filename, stamp_margin=40, include_data=True)`: export to seticore Cap'n Proto `.hits` format (requires `pycapnp`).
* `to_stamps(filename, padding=40, normalized=False, all_beams=True)`: export per-hit filterbank cutouts to a `.stamps.h5` HDF5 file.
