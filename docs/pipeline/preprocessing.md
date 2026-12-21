# Preprocessing

Preprocessing converts the raw power in each gulp into units of signal-to-noise ratio (S/N), so that one
detection threshold applies across the whole band. `GulpPipeline.preprocess()` runs the following steps,
in this order, each switched on by a key in `config['preprocess']` (steps 1, 2, 3 and 4 are on by default):

1. Replace the DC spike at the centre of each coarse channel (`dc_spike`).
2. Flag channels that are not noise-like, using spectral kurtosis (`sk_flag`).
3. Remove the bandpass and normalize the data to S/N (`normalize`).
4. Zero the channels at each coarse-channel edge (`blank_edges`).
5. Zero any extremely bright values (`blank_extrema`).
6. Measure block spectral kurtosis and flag broadband interference (`blk_sk`).

Steps 2 and 6 run only when `normalize` is `True`, because both depend on the normalization statistics.
The [defaults](../usage/config.md#defaults-full-canonical-schema) section lists every setting and its default.

## DC spike removal

FFT-based fine channelization, as in `rawspec`, leaves a spike in the centre bin of every coarse channel.
With `dc_spike` enabled (the default, `'auto'`), hyperseti replaces the `n_chan` bins centred on each DC bin with the mean of the
`n_avg` bins either side, separately for every time step and beam. The defaults are `n_chan = 1` and
`n_avg = 4`; seticore2 replaces 31 bins.

```python
config['preprocess']['dc_spike'] = True                          # n_chan=1, n_avg=4
config['preprocess']['dc_spike'] = {'n_chan': 31, 'n_avg': 4}    # match seticore2
```

To find the DC bins, hyperseti needs the number of fine channels per coarse channel (`nfpc`). It reads
`nfpc` from the file header if present; otherwise it matches the channel width and sampling time against
the known Breakthrough Listen channelizations ([Lebofsky et al. 2019](https://arxiv.org/abs/1906.07391)). For example, a file with 2.79 Hz channels
and 18.25 s samples matches the high-spectral-resolution product, with 1 048 576 fine channels per coarse channel.
If neither works, `dc_spike: 'auto'` skips this step quietly (`dc_spike: True` logs a warning).

## Spectral kurtosis flagging

Normalization needs an estimate of the noise, and bright interference biases that estimate. Hyperseti
therefore flags channels whose time series do not look like noise before it computes any statistics.
Flagged channels are excluded from the noise estimate but stay in the data, so the search still sees them;
each hit records the fraction of its drift path that lies on flagged channels as `flag_frac`.

[Kurtosis](https://en.wikipedia.org/wiki/Kurtosis) measures how far a distribution's tails differ from
those of a normal distribution. 'Spectral kurtosis' (SK) applies the same idea to each frequency channel of
a dynamic spectrum, as laid out by [Nita & Dale (2007)](https://ui.adsabs.harvard.edu/abs/2007PASP..119..805N/abstract).
Hyperseti uses the [generalized SK estimator](https://ui.adsabs.harvard.edu/abs/2010MNRAS.406L..60N/abstract),
which applies to data that have already been averaged in time:

```
SK = ((N_acc × n) + 1) / (n - 1) * (n * (∑x²) / (∑x)² - 1)
```

Here `x` is the time series of one channel, `n` is its length, and `N_acc` is the number of spectra
accumulated in each time step. Hyperseti estimates `N_acc` from the channel width `Δf` and the sampling
time `t` as `N_acc = 2 Δf t`; for the Voyager file, with 2.79 Hz channels and 18.25 s samples, `N_acc = 102`.

The SK value of a channel tells you what dominates it:

* radiometer noise gives SK close to 1;
* a constant tone gives SK close to 0;
* impulsive interference gives SK much larger than 1.

### Using SK for narrowband tone detection

A constant tone has SK close to zero, but the SK distribution is skewed, so a symmetric N-sigma threshold
does not work on SK directly. Taking the logarithm first makes the distribution close to symmetric:

![SK-log-for-memo](https://user-images.githubusercontent.com/713251/164014965-d9cc2009-8989-4395-8e74-c97a6fd1dc54.png)

These data are from the Voyager example, which contains drifting tones and a DC bin. A drifting tone
crosses several frequency bins, so each of those bins sees the tone switch on and off and registers a high
SK value. A tone with zero drift, in contrast, stays in one bin, which then has an SK value near zero.

### Flagging thresholds

Hyperseti flags on log2(SK), with a mean and standard deviation fitted to `setigen` noise data:

```
std_log  = 2 / sqrt(N_acc)
mean_log = -1.25 / N_acc
mask  = log_sk > mean_log + std_log * n_sigma_upper     # impulsive or variable signals
mask |= log_sk < mean_log - std_log * n_sigma_lower     # steady tones
```

Note that the `mean_log` value is empirical rather than derived. By default both tails are flagged at
10 standard deviations, and each flagged channel also flags its two neighbours (`pad_mask`). Because the
lower tail is flagged, steady narrowband tones are excluded from the noise estimate as well.

The `sk_flag` options go in a top-level `sk_flag` section of the config, not under `preprocess`:

```python
config['preprocess']['sk_flag'] = True
config['sk_flag'] = {'n_sigma': 5}            # flag both tails at 5 sigma
config['sk_flag'] = {'flag_lower': False}     # flag impulsive signals only
```

The full set is `n_sigma` (overrides both tails), `n_sigma_upper`, `n_sigma_lower`, `flag_upper`,
`flag_lower` and `pad_mask`. If more than 20% of a gulp is flagged, hyperseti logs a warning; if more
than 98% is flagged, it ignores the mask for that gulp.

## Normalization and bandpass removal

Normalization converts each beam of the gulp to S/N:

```
normalized = (data - level(f)) / scale(f)
```

where `level(f)` and `scale(f)` are the bandpass level and noise at frequency `f`. You choose how hyperseti
estimates them with two settings under `preprocess`: `bandpass.method` selects the bandpass model and
`noise_model` selects the noise estimator. Both ignore flagged channels.

The three bandpass models are:

* `None` or `'poly'`: fit a polynomial of degree `poly_fit` to the time-averaged spectrum and subtract it, then subtract the centre and divide by the noise. With `poly_fit = 0` no polynomial is fitted. This works well when a gulp is much smaller than a coarse channel, because the bandpass over a small part of a coarse channel is close to a low-order polynomial.
* `'moving_median'` (default): divide by a moving median of the time-averaged spectrum (with masked channels excluded and linearly interpolated, and linear edge extrapolation from the un-clamped interior), then normalize by the noise of the flattened data. Narrowband spikes and RFI do not pull the median up. Because this model divides by the bandpass, the noise is uniform even where the gain varies across the gulp.
* `'moving_average'`: divide by a robust moving average of the time-averaged spectrum, recomputed three times while masking points more than 5 standard deviations from it, then normalize by the noise of the flattened data.

Note that some form of bandpass removal is needed in practice. Without it, the slope of the bandpass across
a gulp adds up along high-drift paths and produces many false hits. For example, the `standard` preset with
`max_dd=4.0` and `threshold=10` finds 10 hits in the Voyager file with the default moving-median bandpass,
and 419 with `bandpass=None`. With the `wideband` preset (boxcars up to 512 channels) at the default
threshold of 20, the numbers are 5 and 272.

The moving-median / moving-average window holds `bandpass.n_points` data points (default 10 000), that is
`bandpass.n_points / N_time` channels, so the bandpass error is about 1/√10 000 = 1% of the noise.
For example, the 16-sample Voyager file gives a window of 625 channels. Set `bandpass.window_size` to give the
window in channels directly.

Because these local moving bandpasses fit the continuum over `window_size` channels, they may follow and remove
broadband signals (or fast-drifting signals whose power is spread across a large fraction of the window).
That doesn't matter for a narrowband search. For a wideband search, make `bandpass.window_size` (or
`bandpass.n_points`) much wider than the widest signal you want to detect, or use the polynomial
(`'poly'`) bandpass model.

Each hit also stores the moving bandpass window and the per-gulp centre and spread of the flattened data
(`bandpass_window`, `b0_bp_centre`, `b0_bp_spread`), so `HitBrowser.extract_hit()` and `view_hit()` can
re-normalise a cutout the same way. The cutout's bandpass is re-estimated over the cutout widened by one
window on each side, so it matches the search's S/N units except for the robust clipping and SK mask,
which used statistics from the whole gulp.

The two noise estimators are:

* `'mad'` (default): the median, and 1.4826 times the median absolute deviation, which is robust to interference that SK flagging misses.
* `'std'`: the mean and standard deviation.

Normalization stores the per-channel `level` and `scale` arrays in `data_array.attrs['preprocess']`,
so that `raw = normalized × scale + level`. Later steps use them to recover raw power: `blk_sk`, and the
per-hit `power` and `hit_sk` features. Each hit also records its gulp's mean, noise and flagged fraction
(`b0_gulp_mean`, `b0_gulp_std` and `b0_gulp_flag_frac` for beam 0) and, for a polynomial fit, the
coefficients (`b0_gulp_poly_c0`, ...).

### Choosing a gulp size

Bandpass removal works best when each gulp is much smaller than a coarse channel. `find_et` never lets a
gulp straddle the steep edge between two coarse channels: when the fine channels per coarse channel
(`nfpc`) are known, it plans gulps inside each coarse channel, overlapping so that no signal is lost at a
gulp edge (`pipeline.gulp_size` and `pipeline.n_overlap`; see the [defaults](../usage/config.md#defaults-full-canonical-schema)). Set the size with the `gulp_size`
argument of `find_et` (default `'auto'`, `min(nfpc // 4, 2**18)` when `nfpc` is known, else `2**18`). For the Voyager file, which has 1 048 576 channels per coarse
channel, `2**18` or `2**19` are good choices.

## Block spectral kurtosis and broadband interference

Broadband interference raises the power over many adjacent channels at once, which a per-channel test can
miss. With `blk_sk` enabled, hyperseti follows the seticore2 method: it divides the gulp into subbands of
`n_chan_subband` channels (default 8192), flattens the time-averaged spectrum by the bandpass level, and
computes the standard deviation over mean of each subband after clipping bright channels. This ratio gives
a 'block SK' value, which is close to 1 for noise.

A subband is flagged as broadband interference when its ratio exceeds the noise expectation by `z_det`
standard deviations (default 5). Each detection is then widened by `n_dilate` subbands either side
(default 3).

```python
config['preprocess']['blk_sk'] = True
config['preprocess']['blk_sk'] = {'n_chan_subband': 8192, 'n_dilate': 3, 'z_det': 5.0}
```

Block SK does not change the data. Instead, it adds the `blk_sk` and `in_bb_segment` columns to each hit,
which [screening](../usage/screening.md) rules use to reject interference.

## Blanking

SK flagging does not blank data (i.e. set it to zero), but two other options do:

1. `config['preprocess']['blank_edges'] = N` (or `{'n_chan': N}`) zeroes `N` channels at each edge of every coarse channel, located by absolute channel index, so gulps inside a coarse channel are not touched. This helps where the bandpass falls off steeply at the coarse-channel edges. When the channelisation is unknown, only the two outer edges of the file are blanked. `{'n_chan': N, 'mode': 'gulp'}` blanks the edges of every gulp instead, as older versions did.
2. `config['preprocess']['blank_extrema'] = {'threshold': X}` zeroes every value above `X` after normalization, so it removes signals brighter than S/N `X` before the search. Add `'do_neg': True` to zero values below `-X` as well.
