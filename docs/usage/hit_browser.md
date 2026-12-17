# Investigating hits with HitBrowser

`find_et` returns a `HitBrowser`, which pairs the hit table with the data the hits were found in, so you
can plot any hit straight after a search. It holds two attributes:

* `hit_table`: a Pandas DataFrame of all hits, sorted by decreasing S/N (see [hit table columns](../pipeline/hitsearch.md#hit-table-columns)).
* `data_array`: the `DataArray` of the input file.

```python
hit_browser = find_et(voyager_h5, config, gulp_size=2**18)
display(hit_browser.hit_table)

hit_browser.view_hit(0, padding=128, plot='dual')
```

![image](https://user-images.githubusercontent.com/713251/227728999-1bec6e2f-bfca-4ab7-ae59-d08010ad8a8d.png)

To browse hits that you saved earlier to a [hit database](hit_db.md), call `HitDatabase.browse_obs(obs_id)`,
which returns a `HitBrowser` for that observation. It reloads the data from the file path stored in the
database; if the file has moved, load it yourself and pass it as `browse_obs(obs_id, data_array=...)`.

## Plotting a hit

`view_hit(hit_idx, padding=128, plot='waterfall', show_summary=True, overlay_hit=False, plot_config={})`
plots the hit in row `hit_idx` of the hit table (counting from 0, as `iloc` does). The plot covers the hit's
drift path and signal extent, plus `padding` channels either side. The `plot` argument chooses one of four views:

* `'waterfall'`: the frequency-time data.
* `'dedoppler'`: the dedoppler S/N around the hit.
* `'ddsk'`: the dedoppler spectral kurtosis around the hit.
* `'dual'`: the waterfall and dedoppler plots side by side.

The dedoppler views are recomputed for the plot, using the `optimal` plan out to twice the hit's drift rate,
with at least 32 drift-rate trials. Set `overlay_hit=True` to mark the hit with a cross. With
`show_summary=True` (the default), `view_hit` also returns a one-row summary table, which you can get on its
own from `hit_summary(hit_idx)`: the source name, S/N, start frequency and drift rate.

To pass options to the underlying `hyperseti.plotting` functions, give a dict for each panel:

```python
plot_config = {'waterfall': {'xaxis': 'channel'},
               'dedoppler': {'show_colorbar': False}}
hit_browser.view_hit(0, plot='dual', plot_config=plot_config)
```

## Extracting hit data

`extract_hit(hit_idx, padding, space='cpu', apply_preprocessing=True)` returns the same region that
`view_hit` plots, as a `DataArray`, so you can analyse a hit yourself. Use `space='gpu'` to get a CuPy array
instead of a NumPy one.

With `apply_preprocessing=True`, the data are normalized with the statistics that the pipeline stored in the
hit table: the gulp mean and noise (`bX_gulp_mean`, `bX_gulp_std`), after subtracting any polynomial bandpass.
Note that this does not reproduce the `'moving_average'` bandpass, so data extracted from such a search are
only approximately in S/N units. Note also that `space='gpu'` currently fails with `apply_preprocessing=True`
when the search used a polynomial bandpass (`poly_fit` of 2 or more); extract on the CPU and copy the result with
`cupy.asarray`, or pass `apply_preprocessing=False`.

## Saving hits

`to_db(db, obs_id)` writes the hit table to a [hit database](hit_db.md) under the name `obs_id`, with the
path of the input file so that `browse_obs` can find it again. `db` can be an open `HitDatabase` or a file
name. Note that a file name is opened in mode `'w'`, which overwrites any existing file; to add several
observations to one database, open it once and pass the `HitDatabase` object.
