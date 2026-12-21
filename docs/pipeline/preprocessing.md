# Preprocessing

Preprocessing converts the raw power in each gulp into units of signal-to-noise ratio (S/N), so that one
detection threshold applies across the whole band. `GulpPipeline.preprocess()` runs the following steps,
in the order of the keys in `config['preprocess']`, each switched on by its own `enabled` key (steps 1 to 4
are on by default):

1. Flag channels known in advance to be bad: the channels at each coarse-channel edge (`preflag`).
2. Replace the DC spike at the centre of each coarse channel (`dc_spike`).
3. Flag channels that are not noise-like, using spectral kurtosis (`flagging`, method `sk`).
4. Remove the bandpass and normalize the data to S/N (`normalize`).
5. Zero any extremely bright values (`blank_extrema`).
6. Measure block spectral kurtosis and flag broadband interference (`block_sk`).

Preflagged and flagged channels are left out of the normalization statistics. Preflagged channels are also
zeroed after normalization; flagged channels stay in the data. Steps 3 and 6 run only when
`normalize.enabled` is true, because both depend on the normalization statistics.
The [default settings](../usage/config.ipynb#the-default-settings) section lists every setting and its default.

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
If neither works, `dc_spike: 'auto'` skips this step quietly (`dc_spike: True` logs a warning). Set
`observation.nfpc` to give the value yourself; it then also sets the gulp layout and the edge preflags.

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
10 standard deviations, and each flagged channel also flags its neighbour on each side
(`flagging.padding: 1`). Because the lower tail is flagged, steady narrowband tones are excluded from the
noise estimate as well.

The options go in `preprocess.flagging`. The thresholds belong to the `sk` method, so they sit in its
block; `padding` applies to the combined flags of every method in `method`:

```python
config['preprocess']['flagging'] = False                            # no flagging
config['preprocess']['flagging'] = {'sk': {'n_sigma': 5}}           # flag both tails at 5 sigma
config['preprocess']['flagging'] = {'sk': {'flag_lower': False}}    # flag impulsive signals only
config['preprocess']['flagging'] = {'padding': 0}                   # flag only the channels themselves
```

The `sk` block holds `n_sigma_upper`, `n_sigma_lower`, `flag_upper` and `flag_lower`; `n_sigma` is a
shorthand that sets both thresholds. `method` takes one name or a list, whose flags are combined; `sk` is
the only method so far. If more than 20% of a gulp is flagged, hyperseti logs a warning; if more than 98%
is flagged, it ignores the mask for that gulp.

## Normalization and bandpass removal

Normalization converts each beam of the gulp to S/N:

```
normalized = (data - level(f)) / scale(f)
```

where `level(f)` and `scale(f)` are the bandpass level and noise at frequency `f`. You choose how hyperseti
estimates them in `preprocess.normalize`: `bandpass.method` selects the bandpass model and `method` selects
the noise estimator. Both ignore flagged channels. Each bandpass model keeps its options in a block named
after it (`bandpass.moving_median`, `bandpass.moving_average`, `bandpass.poly`).

The three bandpass models are:

* `'poly'`: fit a polynomial of degree `poly.order` to the time-averaged spectrum and subtract it, then subtract the centre and divide by the noise. With `order: 0`, or with the bandpass switched off (`bandpass.enabled: false`), no polynomial is fitted and only a constant level is subtracted. This works well when a gulp is much smaller than a coarse channel, because the bandpass over a small part of a coarse channel is close to a low-order polynomial.
* `'moving_median'` (default): divide by a moving median of the time-averaged spectrum (with masked channels excluded and linearly interpolated, and linear edge extrapolation from the un-clamped interior), then normalize by the noise of the flattened data. Narrowband spikes and RFI do not pull the median up. Because this model divides by the bandpass, the noise is uniform even where the gain varies across the gulp.
* `'moving_average'`: divide by a robust moving average of the time-averaged spectrum, recomputed three times while masking points more than 5 standard deviations from it, then normalize by the noise of the flattened data.

Note that some form of bandpass removal is needed in practice. Without it, the slope of the bandpass across
a gulp adds up along high-drift paths and produces many false hits. For example, the `standard` preset with
`max_dd=4.0` and `threshold=10` finds 10 hits in the Voyager file with the default moving-median bandpass,
and 419 with the bandpass switched off (`bandpass=None`). With the `wideband` preset (boxcars up to 512 channels) at the default
threshold of 20, the numbers are 5 and 272.

The moving-median / moving-average window holds `n_points` data points (default 10 000), that is
`n_points / N_time` channels, so the bandpass error is about 1/√10 000 = 1% of the noise.
For example, the 16-sample Voyager file gives a window of 625 channels. Set `window_size` in the method's
block (for example `bandpass.moving_median.window_size`) to give the window in channels directly.

Because these local moving bandpasses fit the continuum over `window_size` channels, they may follow and remove
broadband signals (or fast-drifting signals whose power is spread across a large fraction of the window).
That doesn't matter for a narrowband search. For a wideband search, make `window_size` (or `n_points`)
much wider than the widest signal you want to detect, or use the polynomial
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
together with `time_offset`, the per-integration baseline that the moving bandpasses remove (zero for the
polynomial model), so that `raw = (normalized + time_offset[t]) × scale + level`. Later steps use them to
recover raw power: `blk_sk`, and the per-hit `power` and `hit_sk` features. Each hit also records its gulp's mean, noise and flagged fraction
(`b0_gulp_mean`, `b0_gulp_std` and `b0_gulp_flag_frac` for beam 0) and, for a polynomial fit, the
coefficients (`b0_gulp_poly_c0`, ...).

### Choosing a gulp size

Bandpass removal works best when each gulp is much smaller than a coarse channel. `find_et` never lets a
gulp straddle the steep edge between two coarse channels: when the fine channels per coarse channel
(`nfpc`) are known, it plans gulps inside each coarse channel, overlapping so that no signal is lost at a
gulp edge (`pipeline.gulp_size` and `pipeline.n_overlap`; see [gulps and overlap](../usage/config.ipynb#gulps-and-overlap)). Set the size with the `gulp_size`
argument of `find_et` (default `'auto'`, `min(nfpc // 4, 2**18)` when `nfpc` is known, else `2**18`). For the Voyager file, which has 1 048 576 channels per coarse
channel, `2**18` or `2**19` are good choices.

## Block spectral kurtosis and broadband interference

Broadband interference raises the power over many adjacent channels at once, which a per-channel test can
miss. With `block_sk` enabled, hyperseti follows the seticore2 method: it divides the gulp into subbands of
`n_chan_subband` channels (default 8192), flattens the time-averaged spectrum by the bandpass level, and
computes the standard deviation over mean of each subband after clipping bright channels. This ratio gives
a 'block SK' value, which is close to 1 for noise.

A subband is flagged as broadband interference when its ratio exceeds the noise expectation by `z_det`
standard deviations (default 5). Each detection is then widened by `n_dilate` subbands either side
(default 3).

```python
config['preprocess']['block_sk'] = True
config['preprocess']['block_sk'] = {'n_chan_subband': 8192, 'n_dilate': 3, 'z_det': 5.0}
```

Block SK does not change the data. Instead, it adds the `blk_sk` and `in_bb_segment` columns to each hit,
which [screening](../usage/screening.ipynb) rules use to reject interference.

## Blanking

SK flagging does not blank data (i.e. set it to zero), but two other options do:

1. `config['preprocess']['preflag'] = {'edges': N}` (or `{'edges': {'n_chan': N}}`) flags `N` channels at each edge of every coarse channel (32 by default), located by absolute channel index, so gulps inside a coarse channel are not touched: they are left out of the normalization statistics and zeroed afterwards. This helps where the bandpass falls off steeply at the coarse-channel edges. When the channelisation is unknown, only the two outer edges of the file are flagged. `{'edges': {'n_chan': N, 'mode': 'gulp'}}` flags the edges of every gulp instead, as older versions did, and `preflag: false` turns edge flagging off.
2. `config['preprocess']['blank_extrema'] = {'threshold': X}` zeroes every value above `X` after normalization, so it removes signals brighter than S/N `X` before the search. Add `'do_neg': True` to zero values below `-X` as well.
