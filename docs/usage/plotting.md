# Plotting and visual diagnostics

All `hyperseti.plotting` functions work on **CPU without CuPy**; figure-creating functions return `(fig, ax)` or `(fig, axes)` Matplotlib objects so you can customize labels, zoom limits, or save figures directly, while `overlay_hits` draws onto an existing axes and returns `ax`.

## 2D Waterfalls and Dedoppler Spectra

* `imshow_waterfall(data_array, xaxis='channel', yaxis='timestep', ...)`: Plot a dynamic spectrum `(time, beam_id, frequency)`.
* `imshow_dedopp(data_array, xaxis='channel', yaxis='driftrate', ...)`: Plot a dedoppler plane `(drift_rate, beam_id, frequency)`. Non-uniform `stepped` drift plans are automatically rendered with `pcolormesh` so rows sit at their exact physical drift rates.
* `plot_spectrum(data_array, xaxis='channel', reduce='mean', ...)`: Plot a 1D slice/reduction (`'mean'`, `'max'`, `'sum'`, `'std'`). Useful with `fbin='auto'` to inspect an entire coarse channel for PFB roll-off and DC spikes.
* `plot_waterfall_and_dedopp(waterfall, dedopp, ddsk=None, hits=None, ...)`: Plot aligned waterfall, dedoppler, and optional DDSK panels side by side on shared frequency coordinates.

Common `xaxis` modes: `'frequency'` (Hz offset from band centre), `'frequency_mhz'`, `'channel'`, `'channel_offset'`.
Common `yaxis` modes: `'time_elapsed'` / `'timestep'` (waterfalls), `'driftrate'` / `'driftidx'` (dedoppler).

```python
import hyperseti

with hyperseti.load_data(voyager_h5) as ds:
    fig, ax = hyperseti.plot_spectrum(ds, xaxis='frequency_mhz', fbin='auto', log=True)

    # Slice around the Voyager carrier in MHz (works for negative or positive foff)
    stamp = ds.sel_freq(8419.53, 8419.55, space='cpu')
    fig, ax = hyperseti.imshow_waterfall(stamp, xaxis='frequency', yaxis='time_elapsed',
                                         percentile=(1, 99.5), show_spectrum=True)
```

## Overlaying Hits

`overlay_hits(hits, ...)` reads the coordinate metadata (`PlotAxes`) attached by `imshow_waterfall`, `imshow_dedopp`, and `plot_spectrum` so hit markers, drift trajectories, and `show_extent=True` bandwidth bands align in any axis mode:

```python
fig, ax = hyperseti.imshow_waterfall(stamp, xaxis='frequency', yaxis='time_elapsed')
hyperseti.overlay_hits(hit_table, ax=ax, show_extent=True, annotate=True)
```

## Observation-Wide Hit & Screening Summaries

* `plot_hits(hits, x='f_start', y='drift_rate', color_by='snr', ...)`: Quick scatter overview across the full band.
* `plot_hit_summary(hits, figsize=(12, 8))` (also `hb.plot_summary()`): 2x2 diagnostic dashboard showing `(f_start, drift_rate)`, S/N histogram, drift-rate distribution, and `hit_sk`/`ddsk` vs S/N.
* `plot_screening_summary(hits)`: Horizontal bar chart of decoded `SCREEN_FLAGS` rejections alongside passed vs rejected hits in `(frequency, drift_rate)`.

```python
screened = hb.screen('gbt_seticore2')
fig, axes = screened.plot_summary()
fig, axes = hyperseti.plot_screening_summary(screened.hit_table)
```

## Cadence Event & RFI Diagnostics

* `plot_event(events, scans, event_id=0, padding=128, normalize=True, share_clim=False, overlay_all_hits=False, ...)`: Stacked ON/OFF waterfalls across every scan in a cadence, showing matched drift paths (red) and extrapolated paths in non-matching scans (white dotted). Setting `normalize=True` (default) robustly normalizes each scan cutout to S/N units so scans with different raw power levels compare cleanly when `share_clim=True`.
* `plot_cadence_diagnostics(labeled_hits)`: 2-panel diagnostic for `HDBSCANEventSearch.label_hits(scans)` (or `cadence.label_hits()`), showing `(f_start, drift_rate)` and `(drift_rate, log1p(SK))` colored by `event`, `off_match`, `comb_rfi`, `property_rfi`, `zero_drift`, and `off_scan`.
