# Preprocessing

Preprocessing converts the raw power in each gulp into units of signal-to-noise ratio (S/N), so that one
detection threshold applies across the whole band. `GulpPipeline.preprocess()` runs the following steps,
in the order of the keys in `config['preprocess']`, each switched on by its own `enabled` key (steps 1 to 4
are on by default):

1. Flag channels known in advance to be bad: the channels at each coarse-channel edge, and any known-bad
   frequency ranges (`preflag`).
2. Replace the DC spike at the centre of each coarse channel (`dc_spike`).
3. Flag channels that are not noise-like (`flagging`), using spectral kurtosis (method `sk`, the default),
   IQRM (`iqrm`) or SumThreshold (`sumthreshold`).
4. Remove the bandpass and normalize the data to S/N (`normalize`).
5. Zero any extremely bright values (`blank_extrema`).
6. Measure block spectral kurtosis and flag broadband interference (`block_sk`).

Preflagged and flagged channels are left out of the normalization statistics. Preflagged channels are also
zeroed after normalization; flagged channels stay in the data. Steps 3 and 6 run only when
`normalize.enabled` is true, because both depend on the normalization statistics.
The [default settings](../usage/config.ipynb#the-default-settings) section lists every setting and its default.

```mermaid
flowchart TD
    in_data(["<b>Raw gulp DataArray</b><br/>shape (T, B, F)"])

    s1["<b>1. preflag</b><br/>coarse-channel edges + flag files / ranges"]
    s2["<b>2. dc_spike</b><br/>replace coarse-channel DC bin(s) with neighbour mean"]
    norm_chk{"normalize.enabled?"}

    subgraph norm_path ["Normalization & flagging path"]
        direction TB
        s3["<b>3. flagging</b><br/>sk / iqrm / sumthreshold (+ padding)<br/><i>excluded from stats; kept in data</i>"]
        skip_chk{"flagged fraction<br/>> max_flag_frac?"}
        skip_gulp["<b>Skip gulp</b><br/>bypass dedoppler & hitsearch"]
        s4["<b>4. normalize</b><br/>moving_median / moving_average / poly<br/>+ noise (mad / std) → S/N units"]
    end

    s5["<b>5. blank_extrema</b> <i>(optional)</i><br/>zero samples exceeding threshold"]
    s6_chk{"normalize.enabled &<br/>block_sk.enabled?"}
    s6["<b>6. block_sk</b> <i>(optional)</i><br/>subband SK → blk_sk & in_bb_segment"]
    out_data(["<b>Preprocessed gulp</b><br/>S/N units + attrs['preprocess']"])

    in_data --> s1 --> s2 --> norm_chk
    norm_chk -->|"Yes"| s3
    s3 --> skip_chk
    skip_chk -->|"Yes"| skip_gulp
    skip_chk -->|"No"| s4
    s1 -.->|"exclude from stats &<br/>zero after normalize"| s4
    s4 --> s5
    norm_chk -->|"No (steps 3 & 6 skipped)"| s5
    s5 --> s6_chk
    s6_chk -->|"Yes"| s6 --> out_data
    s6_chk -->|"No"| out_data

    classDef io fill:#f5ebe0,stroke:#834b26,stroke-width:1.5px,color:#332e31
    classDef stage fill:#fdf6ec,stroke:#a55a27,stroke-width:1.5px,color:#332e31
    classDef opt fill:#fffaf5,stroke:#a3948f,stroke-width:1.5px,stroke-dasharray:5 3,color:#332e31
    classDef decision fill:#fef3dc,stroke:#c27829,stroke-width:1.5px,color:#332e31
    classDef veto fill:#fdecea,stroke:#b84233,stroke-width:1.5px,color:#6e1f16

    class in_data,out_data io
    class s1,s2,s3,s4 stage
    class s5,s6 opt
    class norm_chk,skip_chk,s6_chk decision
    class skip_gulp veto
```

## Preflag ranges and flag files

Some bands are known to hold interference before any data are read: satellite downlinks, radar or a
site's own equipment. `preflag.ranges` lists such bands inline, and `preflag.file` reads them from a flag
file. Every channel that overlaps a range is treated like an edge channel: it is left out of the
normalization statistics and zeroed afterwards, so the search finds nothing there.

```yaml
preprocess:
  preflag:
    file: [gbt_known_rfi, my_site.csv]   # a bundled list, a YAML or CSV file, or a list of them
    ranges:                              # inline, in MHz
      - {name: gnss_l1, f_lo: 1559.0, f_hi: 1591.0}
```

A flag file is YAML, with the ranges under `ranges:` (an optional `telescope:` key is informational), or
CSV with the header `f_lo,f_hi,name`. The keys are the band keys that [screening](../usage/screening.ipynb) rules use,
so one list of known interference can drive both. A channel is flagged when its interval, its centre
frequency plus or minus half a channel, overlaps `[f_lo, f_hi]`; frequencies are in MHz.

Hyperseti bundles one list, `gbt_known_rfi`. It holds the four Green Bank bands that seticore2 rejects
outright (2245–2255, 7423–7430, 7623–7630 and 8435–8440 MHz), which are also the `reject: true` regions of
the bundled `gbt_seticore2` screening rules. Preflagging them removes those channels before the search
rather than marking hits afterwards. The list is deliberately short; add your site's bands in your own file.

## DC spike removal

FFT-based fine channelization, as in `rawspec`, leaves a spike in the centre bin of every coarse channel,
which can also leak into neighbouring bins. With `dc_spike` enabled (the default, `'auto'`), hyperseti
replaces the bins centred on each DC bin with the mean of the `n_avg` bins either side, separately for
every time step and beam. By default (`n_chan: 'auto'`, `padding: 2`, `n_avg: 4`), hyperseti measures the
leakage extent around each DC bin on the locally MAD-normalized time-averaged profile (scanning outward
until the profile drops to 3σ, up to 128 channels each way) and adds `padding` channels on each side. Pass
an integer `n_chan` to replace a fixed number of bins instead; seticore2 replaces 31 bins.

```python
config['preprocess']['dc_spike'] = True                          # adaptive n_chan='auto', padding=2, n_avg=4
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
shorthand that sets both thresholds. `method` takes one name or a list, whose flags are combined (a channel
flagged by any method is flagged). If more than 20% of a gulp is flagged, hyperseti logs a warning; if more
than 98% is flagged, normalization ignores the mask for that beam. Separately, if the flagged fraction
(excluding preflagged channels) exceeds `flagging.max_flag_frac` (0.6 by default; `None` disables the
check), the pipeline skips dedoppler and hitsearch for that beam and records no hits.

## IQRM and SumThreshold flagging

Two more flagging methods find interference that SK's fixed thresholds miss. Both run on the GPU, and both
can be combined with `sk` in a list:

```python
config['preprocess']['flagging'] = {'method': 'iqrm'}
config['preprocess']['flagging'] = {'method': ['sk', 'sumthreshold']}   # bad channels and broadband RFI
```

[IQRM](https://ui.adsabs.harvard.edu/abs/2022MNRAS.511.1393M/abstract) (inter-quartile range mitigation,
Morello et al. 2022) is a locally adaptive outlier test on a per-channel statistic. It compares each
channel with neighbours at lags of 1, 2, 3, 4, 6, 9, ... channels up to `radius`, marks large differences
with Tukey's rule (more than `threshold` sigma above the median, sigma = IQR / 1.349), and flags a channel
when the neighbours that vote against it are themselves rarely outliers. Hyperseti's version follows the
reference implementation (the `iqrm` package) step for step, with the vote counting done in array
operations so that it handles a million channels at once; the tests check that both give the same mask.
`iqrm.statistic` chooses the statistic:

* `sk` uses log2 of the spectral kurtosis. Because IQRM flags only high values, it runs twice, on +log2 SK
  and on −log2 SK, to catch both impulsive interference and steady tones.
* `cv` uses the coefficient of variation (standard deviation over mean, in time).

IQRM is most useful on bands where the amount of interference varies, because there a single global
threshold is in the wrong place for part of the band. Note that at the default `threshold: 3` it flags about 0.7% of
channels of pure Gaussian noise per run, so about 1.5% with `statistic: sk`. On the Voyager file it flags
2.1% of channels with `sk` and 1.1% with `cv`, mostly from that floor. Because flagged channels only drop out
of the noise statistics, this changes the hit S/N of Voyager's signals by 1–2%. Combining `sk` with `iqrm` on SK puts two
thresholds on one statistic, and `hyperseti_check_config` warns that it is mostly redundant.

[SumThreshold](https://ui.adsabs.harvard.edu/abs/2010MNRAS.405..155O/abstract) (Offringa et al. 2010),
the method used by AOFlagger, looks for runs of samples whose mean is high. Hyperseti applies it to each
(time, channel) sample's residual from a moving-median bandpass, in robust sigma. For windows of M = 1, 2,
4, ..., 32 samples (`window_sizes`) the threshold falls as `threshold / rho ** log2(M)`, from 6 sigma for
one sample; each pass leaves out the samples already flagged and flags all M samples of a window whose
mean exceeds the threshold. Each pass is one CUDA kernel.

Flagging in hyperseti makes a channel mask, so the (time, channel) flags are reduced to channels: a
channel is flagged when more than `max_frac_chan` (0.5) of its samples are flagged. A steady tone, flagged
in every integration, is masked; a broadband burst in a single integration is not, because it covers only
one time step of each channel (masking single integrations needs time flags, which are planned).
`axes: frequency`, the default, runs the windows across channels at each time step. `axes: time` or
`both` also sums along each channel, which flags channels crossed by slowly drifting signals and raises
their `flag_frac`; `hyperseti_check_config` warns about it. On the Voyager file SumThreshold flags 309 of
1 048 576 channels.

With one time step, `sk` and `iqrm` are skipped (they need a time series); `sumthreshold` still runs.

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

* `'poly'` fits a polynomial of degree `poly.order` to the time-averaged spectrum and subtracts it, then subtracts the centre and divides by the noise. With `order: 0`, or with the bandpass switched off (`bandpass.enabled: false`), no polynomial is fitted and only a constant level is subtracted. This works well when a gulp is much smaller than a coarse channel, because the bandpass over a small part of a coarse channel is close to a low-order polynomial.
* `'moving_median'` (the default) divides by a moving median of the time-averaged spectrum, then normalizes by the noise of the flattened data. The median leaves out masked channels and interpolates linearly across them, and extrapolates linearly to the edges from the un-clamped interior. Narrowband spikes and RFI do not pull the median up. Because this model divides by the bandpass, the noise is uniform even where the gain varies across the gulp.
* `'moving_average'` divides by a robust moving average of the time-averaged spectrum, which it recomputes three times while masking points more than 5 standard deviations from it, then normalizes by the noise of the flattened data.

Note that some form of bandpass removal is needed in practice. Without it, the slope of the bandpass across
a gulp adds up along high-drift paths and produces many false hits. For example, the `standard` preset with
`max_dd=4.0` and `threshold=10` finds 11 hits in the Voyager file with the default moving-median bandpass,
and 220 with the bandpass switched off (`bandpass=None`). With the `wideband` preset (boxcars up to 512 channels) at the default
threshold of 20, the numbers are 4 and 165.

The window of the moving-median and moving-average models holds `n_points` data points (default 10 000), that is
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
re-normalize a cutout the same way. The cutout's bandpass is re-estimated over the cutout widened by one
window on each side, so it matches the search's S/N units except for the robust clipping and SK mask,
which used statistics from the whole gulp.

The two noise estimators are:

* `'mad'` (the default) uses the median and 1.4826 times the median absolute deviation, which is robust to interference that SK flagging misses.
* `'std'` uses the mean and standard deviation.

One noise value is used for the whole gulp. Where interference fills much of a gulp it raises even the median
absolute deviation (by up to three times in crowded GBT L-band data), and lowers the S/N of every signal there by the
same factor. `noise_cap` prevents this: the noise may be at most `noise_cap` (1.1 by default) times that of the
quiet parts of the gulp, the quietest 2% of its 64-channel blocks (wider for fewer than 16 time steps). The limit is never set below the noise
expected from the radiometer equation. It applies to `'mad'` with a moving bandpass, and changes nothing in clean
gulps; `noise_cap: null` switches it off.

Noise power is slightly skewed, so its mean lies above its median, and it is the mean that adds up along a
drift path. With `'mad'`, hyperseti therefore adds the expected difference to the median. For noise averaged
over `N_acc` spectra it is `1 / (3 √N_acc)` standard deviations, and `N_acc` follows from the measured noise.
For GBT high-resolution data this is only 0.033, but without it noise would have a mean S/N of 0.7 along
paths at 4 Hz/s.

Normalization stores the per-channel `level` and `scale` arrays in `data_array.attrs['preprocess']`,
together with `time_offset`, the per-integration baseline that the moving bandpasses remove (zero for the
polynomial model), so that `raw = (normalized + time_offset[t]) × scale + level`. Later steps use them to
recover raw power for `blk_sk` and for the per-hit `power` and `hit_sk` features. Each hit also records its gulp's mean, noise and flagged fraction
(`b0_gulp_mean`, `b0_gulp_std` and `b0_gulp_flag_frac` for beam 0) and, for a polynomial fit, the
coefficients (`b0_gulp_poly_c0`, ...).

### Choosing a gulp size

Bandpass removal works best when each gulp is much smaller than a coarse channel. `find_et` never lets a
gulp straddle the steep edge between two coarse channels: when the fine channels per coarse channel
(`nfpc`) are known, it plans gulps inside each coarse channel, overlapping so that no signal is lost at a
gulp edge. The `pipeline.gulp_size` and `pipeline.n_overlap` settings control this layout, and the section on
[gulps and overlap](../usage/config.ipynb#gulps-and-overlap) in the configuration guide explains how the overlap is chosen. Set the size with the `gulp_size`
argument of `find_et` (default `'auto'`, starting from `min(nfpc // 4, 2**18)` when `nfpc` is known, else `2**18`,
and nudged up by at most 15% when overlap is active so overlapping gulps cover each coarse channel without a short tail gulp). For the Voyager file, which has 1 048 576 channels per coarse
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

1. `config['preprocess']['preflag'] = {'edges': N}` (or `{'edges': {'n_chan': N}}`) flags `N` channels at each edge of every coarse channel (32 by default). It locates them by absolute channel index, so gulps inside a coarse channel are not touched. The flagged channels are left out of the normalization statistics and zeroed afterwards, which helps where the bandpass falls off steeply at the coarse-channel edges. When the channelization is unknown, only the two outer edges of the file are flagged. `{'edges': {'n_chan': N, 'mode': 'gulp'}}` flags the edges of every gulp instead, as older versions did, and `preflag: false` turns edge flagging off.
2. `config['preprocess']['blank_extrema'] = {'threshold': X}` zeroes every value above `X` after normalization, so it removes signals brighter than S/N `X` before the search. Add `'do_neg': True` to zero values below `-X` as well.
