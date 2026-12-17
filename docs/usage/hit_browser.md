# Investigating hits with HitBrowser

`find_et` returns a `HitBrowser`, which pairs the hit table with the data the hits were found in, so you
can filter, export, and plot any hit straight after a search—or later on a CPU-only machine. It holds two primary attributes:

* `hit_table`: a Pandas DataFrame of all hits, sorted by decreasing S/N (see [hit table columns](../pipeline/hitsearch.md#hit-table-columns)).
* `data_array`: the `DataArray` of the input file (and optional `config`, if provided or loaded from a `HitDatabase`).

```python
hit_browser = find_et(voyager_h5, config, gulp_size=2**18)
display(hit_browser.hit_table)

hit_browser.view_hit(0, padding=128, plot='dual', overlay_hit=True)
```

![image](https://user-images.githubusercontent.com/713251/227728999-1bec6e2f-bfca-4ab7-ae59-d08010ad8a8d.png)

To browse hits that you saved earlier to a [hit database](hit_db.md), call `HitDatabase.browse_obs(obs_id)`,
which returns a `HitBrowser` for that observation. It reloads the data from the file path stored in the
database; if the file has moved to another directory or machine, pass `data_dir='/path/to/data'` or load it
yourself and pass `browse_obs(obs_id, data_array=...)`.

`HitBrowser` supports context management (`with db.browse_obs(...) as hb:`) and `hb.close()` to release
the underlying HDF5 file handle when you are finished.

## Filtering and sorting hits

`HitBrowser` exposes immutable helpers that return a new `HitBrowser` sharing the same `data_array`:

* `filter(mask_or_fn=None, *, min_snr=None, max_snr=None, min_drift=None, max_drift=None, abs_min_drift=None, f_min=None, f_max=None, screen_pass=None, beam_idx=None)`: filter by common criteria or a custom mask/callable.
* `query(expr)`: filter with a Pandas query string (e.g. `hb.query("snr > 25 and abs(drift_rate) > 0.05")`).
* `sort_values(by='snr', ascending=False)`: sort the hit table.
* `head(n=5)` and `len(hb)`: quick inspection in notebooks.

```python
candidates = (
    hit_browser
    .filter(min_snr=20, abs_min_drift=0.05, screen_pass=True)
    .sort_values('snr', ascending=False)
)
```

## Plotting a hit

`view_hit(hit_idx, padding=128, show_summary=True, plot='waterfall', overlay_hit=False, plot_config={}, ax=None)`
plots the hit in row `hit_idx` of the hit table (counting from 0, as `iloc` does; you can also pass a `pd.Series` row directly).
The plot covers the hit's drift path and signal extent, plus `padding` channels either side, clamped safely at band edges.
The `plot` argument chooses one of four views:

* `'waterfall'`: the frequency-time data.
* `'dedoppler'`: the dedoppler S/N around the hit.
* `'ddsk'`: the dedoppler spectral kurtosis around the hit.
* `'dual'`: the waterfall and dedoppler plots side by side.

All four modes work both **with and without a GPU** (without CuPy, `'dedoppler'` and `'ddsk'` use a pure-NumPy stamp dedopplerer).
Set `overlay_hit=True` to plot the hit's drift trajectory across the waterfall and a marker on the dedoppler peak.
With `show_summary=True` (the default), `view_hit` displays/returns a one-row summary DataFrame (which you can get on its
own from `hit_summary(hit_idx)`); with `show_summary=False`, it returns `(fig, ax)` (or `(fig, (ax0, ax1))` for `'dual'`).

To pass options to the underlying `hyperseti.plotting` functions (such as `xaxis='frequency'`, `yaxis='time_elapsed'`,
`percentile=(1, 99)`, `log=True`), pass a dict for each panel:

```python
plot_config = {
    'waterfall': {'xaxis': 'frequency_mhz', 'yaxis': 'time_elapsed', 'percentile': (1, 99)},
    'dedoppler': {'xaxis': 'frequency_mhz', 'show_colorbar': False},
}
hit_browser.view_hit(0, plot='dual', overlay_hit=True, plot_config=plot_config)
```

### Contact sheets and interactive browsing

* `view_hits(indices=None, ncols=3, max_hits=9, padding=128, plot='waterfall', overlay_hit=True, **kwargs)`: plot a multi-panel grid of hits (`'waterfall'`, `'dedoppler'`, or `'ddsk'`).
* `interact(padding=128, plot='dual', **kwargs)`: launch an `ipywidgets` slider/dropdown hit inspector inside Jupyter notebooks (requires `ipywidgets`).

## Extracting hit data

`extract_hit(hit_idx, padding=128, space='cpu', apply_preprocessing=True)` returns the cutout around `hit_idx` as a `DataArray`
so you can analyse a hit directly. Use `space='gpu'` to keep the cutout as a CuPy array when a GPU is available.

With `apply_preprocessing=True`, the cutout is normalized using the per-beam gulp statistics stored in the hit table
(`b{beam_idx}_gulp_mean`, `b{beam_idx}_gulp_std`, and any polynomial fit `b{beam_idx}_gulp_poly_c*`).
Note that this does not reproduce `'moving_average'` bandpass division exactly, so cutouts from a moving-average search
are only approximately in S/N units.

## Saving and exporting hits

* `to_db(db, obs_id, mode='a', overwrite=False)`: write hits to an open `HitDatabase` or file path (appends by default rather than overwriting existing observations).
* `to_csv(filename)`: write the hit table to CSV.
* `to_dat(filename, max_drift_rate=None, extra_columns=False)`: export to turboSETI `.dat` format.
* `to_hits(filename, stamp_margin=40, include_data=True)`: export to seticore Cap'n Proto `.hits` format (requires `pycapnp`).
