# Dedoppler

Hyperseti searches for drifting signals on the GPU with three dedoppler kernels. The default kernel,
`jetsum`, uses the [ESAM](#esam) algorithm to search drift rates, Doppler smearing, and signal widths
(boxcar or Lorentzian) together without storing a dedoppler plane; the [ESAM](#esam) and
[jetsum kernel](#jetsum-kernel) sections describe it. The `ddsk` and `dedoppler` kernels run a
brute-force dedoppler search, with `ddsk` also computing the dedoppler spectral kurtosis (DDSK),
which the next section describes.

```mermaid
flowchart TD
    gulp(["<b>Preprocessed gulp</b><br/>(T, B, F) in S/N units"])
    plan["<b>Drift-rate plan</b><br/>'hybrid' (doubling with the drift rate),<br/>'stepped' (doubling every T trials) or 'optimal' (uniform Δḟ)"]
    kernel{"dedoppler.kernel"}

    subgraph bf_path ["Brute-force path (stores dedoppler plane)"]
        direction TB
        dd_sum["<b>GPU dedoppler kernel</b><br/>shift-and-sum along round(s · i / (N_time − 1))"]
        dd_sk["<b>GPU DDSK kernel</b><br/>shift-and-sum + path spectral kurtosis"]
        plane["<b>dedopp_raw</b><br/>shape (N_dd, B, F)"]
        sk_plane["<b>dedopp_sk</b><br/><i>unfiltered path SK plane</i>"]
        filt_chk{"B > 1 or<br/>apply_smearing_corr?"}
        sc["<b>CUDA smear_corr</b><br/>convolve width B with drift-row smearing S<br/>trapezoidal filter (L = B + S − 1), unit-variance norm"]
        raw["<b>Use dedopp_raw directly</b><br/>(B = 1, smearing off)"]

        dd_sum --> plane
        dd_sk --> plane
        dd_sk -.-> sk_plane
        plane --> filt_chk
        filt_chk -->|"Yes"| sc
        filt_chk -->|"No"| raw
    end

    subgraph esam_path ["ESAM path: jetsum (no stored dedoppler plane)"]
        direction TB
        esam_tree["<b>ESAM dyadic tree</b><br/>deduplicated partial sums over<br/>'exact' or 'boxcar' smearing masks"]
        js_mode{"jetsum.lorentzian?"}
        js_box["<b>Boxcar width doubling</b><br/>pairwise sums for B = 1, 2, 4, …<br/>+ narrow B = 1 pass"]
        js_lor["<b>Lorentzian filter bank</b><br/>unit-L2 FWHM templates for<br/>plasma-broadened signals"]
        js_pick["<b>Best-trial reduction</b><br/>keep winning (drift, width) per channel;<br/>compute ddsk at hits only"]

        esam_tree --> js_mode
        js_mode -->|"No"| js_box --> js_pick
        js_mode -->|"Yes"| js_lor --> js_pick
    end

    hs_in(["<b>To Hitsearch</b><br/>max-reduced (B, F) S/N, driftrate_idx & optional ddsk"])

    gulp --> plan --> kernel
    kernel -->|"'dedoppler'"| dd_sum
    kernel -->|"'ddsk'"| dd_sk
    kernel -->|"'jetsum'"| esam_tree
    sc --> hs_in
    raw --> hs_in
    sk_plane -.->|"sampled at hit peak"| hs_in
    js_pick --> hs_in

    classDef io fill:#f5ebe0,stroke:#834b26,stroke-width:1.5px,color:#332e31
    classDef stage fill:#fdf6ec,stroke:#a55a27,stroke-width:1.5px,color:#332e31
    classDef opt fill:#fffaf5,stroke:#a3948f,stroke-width:1.5px,stroke-dasharray:5 3,color:#332e31
    classDef decision fill:#fef3dc,stroke:#c27829,stroke-width:1.5px,color:#332e31

    class gulp,hs_in io
    class plan,dd_sum,dd_sk,plane,sc,raw,esam_tree,js_box,js_lor,js_pick stage
    class sk_plane opt
    class kernel,filt_chk,js_mode decision
```

## DDSK kernel

As [technote #4](https://github.com/UCBerkeleySETI/hyperseti/blob/master/docs/technotes/04_sk_flag.md) explains,
a drifting tone crosses frequency bins, so each bin it passes through registers a high kurtosis value. A tone
with zero drift, in contrast, stays in its own frequency bin, and that bin has a near-zero kurtosis value.

You can therefore compute the spectral kurtosis (SK) estimator along each drift-rate trial, just as the dedoppler
sums power along it. The figure below shows SK computed along a range of drift-rate trials for a time-varying
signal and a constant tone.

![Spectral kurtosis along drift-rate trials for a time-varying signal and a constant tone](https://user-images.githubusercontent.com/713251/115005455-751fa780-9eda-11eb-9456-c536ec47e54c.png)

Unlike the regular dedoppler sum, the SK 'peak' is zero for the constant tone (low SK) and large for the
time-varying signal, so DDSK carries information that the power sum alone does not.

The ['ddsk' kernel](https://github.com/UCBerkeleySETI/hyperseti/blob/master/hyperseti/kernels/dedoppler.py)
computes SK and the regular dedoppler sum at the same time, and adds a `ddsk` column to the hits. For example,
a Voyager 1 run gives these hits:

```
     drift_rate      f_start           snr  driftrate_idx  channel_idx  beam_idx  boxcar_size      ddsk  n_integration
6    -0.000000  8419.921871  48011.296875            0.0     524289.0       0.0          4.0  0.000373           16.0
8    -0.382660  8419.297025    447.540619           40.0     747930.0       0.0          4.0  0.385157           16.0
9    -0.382660  8419.274369     61.139175           40.0     756039.0       0.0          4.0  5.339909           16.0
7    -0.373093  8419.319360     59.822662           39.0     739936.0       0.0          4.0  4.278475           16.0
```

The table contains three kinds of hit:
* Row 6 is the DC bin, which has a very low `ddsk` at zero drift.
* Row 8 is the carrier, which has `ddsk` < 1 (less than the chi-squared expectation), meaning it is somewhat
  stable.
* Rows 9 and 7 are the two sidebands, which have high `ddsk` values because of the modulation.

DDSK still needs real-world testing to show when it is useful, but the following should hold:
* 'Drifting squiggles' caused by unstable local oscillators (LOs) will have high `ddsk`.
* Bright, local, impulsive radio-frequency interference (RFI) will have high `ddsk`.
* Stable drifting tones will have `ddsk` < 1.
* Very low values of `ddsk` probably mean that the signal is local RFI, because we would expect a distant signal
  to show some scintillation; this expectation needs verifying.


## Doppler smearing

If a narrowband signal drifts quickly, its power is smeared across several frequency channels within each
time step. The number of channels smeared in one time step is

```
N = t * drift_rate / Δf
```

where `t` is the length of a time step and `Δf` is the channel width. For example, a signal drifting at
10 Hz/s crosses 10 channels of 1 Hz width in a 1 s time step.

Smearing reduces the signal-to-noise ratio (S/N) of a single channel by a factor of about N. In incoherent
searches (i.e. on power spectra), summing N neighbouring channels recovers a factor of √N of that loss.

The `apply_smearing_corr=True` argument of `dedoppler()` applies this correction: for every drift-rate trial,
it sums the channels a signal at that drift rate sweeps in one time step, scaled to keep the noise at unit
variance. It is on by default. On the Voyager 1 test file it raises the carrier from S/N 810 to 1078
with the `ddsk` kernel, close to the ideal matched-filter value of about 1053.

N is rarely a whole number, and `dedoppler.smearing_width` sets how the pipeline rounds it for the `dedoppler`
and `ddsk` kernels:

* `next` (the default) sums `floor(N) + 1` channels, because a tone also covers part of the channels at both ends of its path.
* `nearest` rounds N to the nearest whole number.

`next` finds more faint tones. In simulated noise with a threshold of 7, it found 70% of tones that cross 1.4 channels
per time step, against 43% for `nearest`, and the two are within a few per cent of each other above 1.6 channels.
`nearest` can report a higher S/N for bright tones that cross close to a whole number of channels: with `next`, their S/N is
up to about a quarter lower at one channel per time step, and about 10% lower at two or three. Such tones are still
found, but the trials are ranked by S/N per root smearing channel, which then prefers a neighbouring trial with a
narrower filter.

## Boxcar trials and the smearing correction

[Boxcar trials](hitsearch.md#boxcar-trials-and-merging) (`dedoppler.boxcar_search`) look for
signals wider than one channel. A boxcar along frequency commutes with the dedoppler shift-and-sum, so the
pipeline runs the dedoppler once per gulp and applies each boxcar to the dedoppler output, rather than
rerunning the dedoppler for every width. The width boxcar (B channels) and the smearing boxcar (S channels
for that drift row) are applied as one filter, their convolution: a trapezoid with weights
min(k + 1, B, S, L - k) over L = B + S - 1 channels. The filtered sum is divided by the square root of the
sum of squared weights, so white noise keeps unit variance and S/N stays calibrated for any combination of
boxcar width and smearing. Near band edges, only the in-band weights count. A single CUDA kernel
(`kernels.smear_corr`) does this; `processing.dedoppler.apply_matched_filter()` is the entry point and
`utils.filter.boxcar_smear_sumsq()` gives the normalization.

The DDSK plane is computed on the unfiltered data, so `ddsk` doesn't depend on the boxcar width.
`processing.dedoppler.apply_boxcar_drift` is a slower Python version of the smearing correction alone, kept for
comparison.

## ESAM

Efficient Summation of Arbitrary Masks (ESAM; Gupta et al. 2025,
[doi:10.1017/pasa.2025.10050](https://doi.org/10.1017/pasa.2025.10050)) is a generalized, more flexible
evolution of the [Taylor tree](https://ui.adsabs.harvard.edu/abs/1974A&AS...15..367T) and the fast dispersion
measure transform (FDMT; Zackay & Ofek 2017,
[doi:10.3847/1538-4357/835/1/11](https://doi.org/10.3847/1538-4357/835/1/11)). Whereas Taylor trees and FDMT
are tied to fixed linear or dispersion-law sums, ESAM compiles a shared summation plan for any bank of
two-dimensional time–frequency masks.

The algorithm runs in two stages:

1. **Ahead-of-time planning:** each search template (a drift path together with its per-integration Doppler
   smearing footprint) is encoded as a sequence of per-timestep 1D channel masks and relative shifts. ESAM
   recursively bisects the time axis into a dyadic binary tree and deduplicates identical sub-band sums at
   every level, so overlapping segments shared by neighbouring drift trials are computed once and reused.
2. **Tiled GPU evaluation:** at runtime, the compiled plan runs across chunks of the frequency axis, keeping
   intermediate sums compact in GPU cache and never storing a full `(N_dd, B, F)` dedoppler plane in device
   memory.

In `hyperseti`, ESAM powers the [`jetsum` kernel](#jetsum-kernel). Stacking pairwise boxcar doubling on top
of the ESAM sums lets each additional width cost roughly one addition per channel, cutting 10-width search
time by ~9× and peak GPU memory by ~4× on $2^{20}$-channel gulps compared with filtering a stored dedoppler
plane one width at a time. The same framework also evaluates non-boxcar profiles – including the
[Lorentzian matched-filter bank](#lorentzian-matched-filter-bank) for plasma-broadened carriers (Gajjar &
Brown 2026) – and extends naturally to curved or accelerating trajectories. See [TN-21](../technotes/21_esam.md)
for the mathematical background and [TN-24](../technotes/24_jetsum_kernel.md) for GPU benchmarks.

## Jetsum kernel

The `ddsk` and `dedoppler` kernels store the dedoppler plane, then filter it and search it for peaks once per
boxcar width. With `dedoppler.kernel: jetsum`, the default, one search covers every drift rate and boxcar width, with the
smearing correction included, and returns the best drift rate and width for each channel. It never stores the
dedoppler plane. The search uses [jetsum](https://github.com/telegraphic/jetsum), a GPU implementation of the
ESAM algorithm, which [technote 21](../technotes/21_esam.md) introduces.
[Technote 24](../technotes/24_jetsum_kernel.md) explains the search in detail and gives the measurements.
jetsum is installed with hyperseti.

This config searches for signals of 1 to 32 channels in width, corrected for smearing:

```yaml
dedoppler:
  kernel: jetsum
  apply_smearing_corr: true
  boxcar_search:
    enabled: true
    n_trials: 6
```

On the command line, the same search is `findET <file> --kernel jetsum --n-boxcar 6`.

The drift-rate grid, the drift-rate plans, peak finding, iterative blanking and the hit table are the same as
for the other kernels. The `ddsk` column is filled in too, but only at the hits.

### Smearing options

`dedoppler.jetsum.smearing` sets how the search corrects for smearing when `apply_smearing_corr` is true:

* `exact` (the default) sums the channels that the drifting tone crosses in each integration. It allows for tones that
  start anywhere in a channel.
* `boxcar` sums the same number of channels in every integration: the drift in one integration, rounded down. The other
  kernels sum one channel more by default (see [Doppler smearing](#doppler-smearing)).

The two are close in sensitivity. For tones of S/N 100 injected at 79 drift rates, the S/N with `exact` averaged 1.1%
higher than with `boxcar`, and ranged from 2% lower to 19% higher depending on the drift rate. With four
boxcar widths the average gain was 0.3%, and the range was 1% lower to 4% higher.

### Lorentzian matched-filter bank

For spectrally broadened drifting signals (such as plasma-scattered narrowband carriers), `dedoppler.jetsum.lorentzian`
replaces boxcar width trials with a bank of unit-L2 Lorentzian matched-filter templates of increasing FWHM
(from `bliss-broadened-signals`), evaluated in frequency chunks on top of ESAM with exact smearing-aware noise
normalization (`jetsum.filter_norms`):

```yaml
dedoppler:
  kernel: jetsum
  apply_smearing_corr: true
  jetsum:
    lorentzian:
      enabled: true
      widths: [1, 3, 8, 20, 50, 120]   # FWHM in channels (strictly increasing)
      width_tol: 0.03                   # pick narrowest template within 3% of max S/N
```

The search returns both the single-channel narrow pass (with `S/N / √S` ranking) and the Lorentzian-bank pass,
which are merged and iteratively blanked like boxcar trials. Each hit's `boxcar_size` records its winning template
FWHM in channels, and gulp overlap (`_auto_overlap`) automatically widens to cover the broadest template.
`dedoppler.jetsum.lorentzian` cannot be enabled alongside `dedoppler.boxcar_search`.

Blanked samples are left out of both the sum and the noise of each template, so S/N stays calibrated in later blanking
iterations and at the edges of the band. Filters with less than half of their noise variance on valid samples give 0.
Samples that are not finite are treated as blanked. A `jetsum` built from GitHub before the 0.5.0 release on PyPI may
lack this, and then raises an `ImportError` when the Lorentzian bank is enabled.

### Choice of the best trial

Without boxcar trials, the best drift rate for a channel is the one with the highest S/N divided by √S, where S
is the number of smeared channels. This is the rule that the other kernels use. It stops a filter that is much
wider than the signal from winning at the wrong drift rate.

A search with boxcar trials gives two results from one pass over the data. The first is for filters one channel wide and
uses the rule above, so that a narrow signal next to a wide one is still found. The second covers all widths, and
chooses the drift rate and width with the highest S/N. If the widest boxcar wins, the signal may be wider still,
and S/N alone would favour drift rates with more smearing. For those hits only, the drift rate is chosen again
with the first rule. The hits of both results are then merged as in any other boxcar search.

Because only the best width in each channel is kept, a boxcar search with `jetsum` returns a different set of
hits from `ddsk` where broadband interference is strong. In the L-band gulp we tested, it returned fewer. In an
injection test with tones and signals 12 and 60 Hz wide, the two kernels recovered the same fraction of signals to
within 1%.

### Speed

The table gives the median time to search one simulated gulp of 2^20 channels and 16 time samples once, including peak
finding but not preprocessing. The threshold was 20, and the GPU, an NVIDIA RTX A4500, was otherwise idle.
`python benchmarks/search_kernels.py` repeats the measurement on your own GPU. This table and the memory figures
below were measured with the `stepped` plan and `jetsum` 0.5.0. The section on the [hybrid plan](#hybrid-plan) shows
what changes with that plan, which is now the default for `jetsum`.

| `max_dd` | Boxcar widths | `ddsk` | `jetsum` |
|---|---|---|---|
| 4 Hz/s | 1 | 22 ms | 19 ms |
| 4 Hz/s | 2 | 27 ms | 26 ms |
| 4 Hz/s | 6 | 58 ms | 27 ms |
| 4 Hz/s | 10 | 287 ms | 34 ms |
| 10 Hz/s | 1 | 28 ms | 27 ms |
| 10 Hz/s | 2 | 38 ms | 34 ms |
| 10 Hz/s | 6 | 88 ms | 35 ms |
| 10 Hz/s | 10 | 394 ms | 44 ms |

The gain comes from the boxcar trials: the two kernels take about the same time with one or two widths, and `jetsum` is 9
times faster with 10. With one width and either a small gulp (2^18 channels) or many time samples (64), `jetsum` was
10 to 15% slower than `ddsk`.

jetsum plans its sums once for each gulp size. `dedoppler.jetsum.planner: estimate` (the default) plans in
about 0.1 s. `measure` and `patient` time several plans on the GPU first, which took 0.4 to 15 s in our tests. They
made the sums up to about a quarter faster, but their plans can need far more memory: up to 3.1 GiB for a gulp that took 0.24 GiB with
`estimate`. Use them only for long searches on a GPU with memory to spare.

### GPU memory and boxcar trials

Extra boxcar widths need almost no extra GPU memory, with any kernel. `dedoppler` and `ddsk` store the dedoppler plane
once and filter it for one width at a time. `jetsum` stores no plane, and its buffers grow by about 10% when boxcar trials are switched on
and hardly at all after that. Choose the number of widths for the signals that you want to find and for the run time, not for the memory.

The table gives the largest amount of GPU memory in use during the search of one gulp, with one beam and 16 time
samples, for 1 to 10 boxcar widths. It includes the gulp itself and preprocessing. CuPy keeps freed blocks for reuse, so
`nvidia-smi` shows about 50 to 350 MiB more, plus about 200 MiB for CUDA.

| Channels per gulp | `max_dd` | `dedoppler` | `ddsk` | `jetsum`, one width | `jetsum`, 10 widths |
|---|---|---|---|---|---|
| 2^18 | 4 Hz/s | 182 MiB | 331 MiB | 198 MiB | 222 MiB |
| 2^18 | 10 Hz/s | 226 MiB | 419 MiB | 248 MiB | 278 MiB |
| 2^20 | 4 Hz/s | 727 MiB | 1323 MiB | 431 MiB | 431 MiB |
| 2^20 | 10 Hz/s | 903 MiB | 1675 MiB | 431 MiB | 431 MiB |

At 2^20 channels, `jetsum` needs less memory than preprocessing does, which sets the 431 MiB. For other cases:

* `ddsk` needs about `8 × N_drift × N_beam × N_chan` bytes, and `dedoppler` half of that. The `stepped` plan keeps `N_drift`
  small: at 4 Hz/s and 2^18 channels, the `optimal` plan raised `ddsk` from 331 to 1599 MiB, but `jetsum` with 10 widths only
  from 222 to 251 MiB.
* `jetsum` searches a block of channels in one beam at a time, so its buffers grow little with the gulp size and do not
  grow with the number of beams. With 4 beams at 4 Hz/s and 2^18 channels, `ddsk` used 1316 MiB and `jetsum` with 10 widths
  used 336 MiB.
* Interference raises the peak. Comb blanking, which is on by default, transforms rows of the dedoppler plane, and
  `jetsum` first has to compute those rows. In two L-band gulps of 2^20 channels with strong interference, at 4 Hz/s, the
  peaks were 1.5 to 1.9 GiB for `ddsk` and 0.6 to 1.8 GiB for `jetsum`. Where interference is strong, allow for up to 0.7 GiB
  more than the table gives for `ddsk`, and 1.4 GiB more for `jetsum`.

If a search runs out of memory, use `jetsum` with the `estimate` planner, or reduce `pipeline.gulp_size` or
`dedoppler.max_dd`. Reducing `n_trials` does not help.

## Drift-rate grid

A drift path is defined by its total channel shift `s` between the centres of the first and last time
samples, which are `(N_time - 1) * t` apart. At time step `i` the path is offset by
`round(s * i / (N_time - 1))` channels, rounded half away from zero, so every integer `s` ends on a distinct
channel and the reported drift rate is the slope of the path that was summed. The drift-rate step is
therefore

```
dd = df / ((N_time - 1) * t)
```

as in bliss; the Taylor-tree codes use their padded time length instead. One helper,
`utils.drift.drift_offsets()`, defines the path for the dedoppler, blanking, hit-feature and plotting code.
Time is not padded to a power of two: that is a Taylor-tree requirement, and neither ESAM (`jetsum`) nor
the brute-force kernels need it. Drift rates are still quantized to the grid: on Voyager 1 the carrier is reported at
-0.3674 Hz/s, the same as bliss reports, whereas a fit to the data gives -0.372 Hz/s.

## Drift-rate plans

The dedoppler kernels in hyperseti can search any set of drift rates; they do not have to be
uniformly spaced. Three drift-rate plans are available: `'hybrid'`, `'stepped'` and `'optimal'`. The default,
`dedoppler.plan: auto`, chooses `'hybrid'` for the `jetsum` kernel and `'stepped'` for the other kernels. We recommend it for
searches, and `'optimal'` for follow-up.

### Optimal plan

The optimal plan sets the drift-rate step to the dedoppler resolution, which is the smallest step the
dedoppler search can make. That step belongs to a signal that drifts across one channel between the first and
last time samples:

```
dd = df / ((N_time - 1) * t)
```

where `dd` is the dedoppler resolution in Hz/s, `df` is the frequency resolution in Hz, and `(N_time - 1) * t`
is the time between the first and last samples. The section on the [drift-rate grid](#drift-rate-grid) explains
how drift paths are measured between those samples. For example, for a 5-minute (300 s) observation with 3 Hz
channel resolution, the dedoppler resolution is about 0.01 Hz/s.

The optimal plan searches every possible dedoppler trial up to `max_dd` (in Hz/s), so the number of trials
required (`N_dd`) is

```
N_dd = max_dedopp / dd
```

For example, a search up to 10 Hz/s with 0.01 Hz/s resolution requires 1000 trials. Storing an array with
`N_dd` trials and `N_chan` channels of float32 data takes `N_dd x N_chan x 4` bytes. If you read 2^20 (about
1 million) channels per gulp, a search up to 10 Hz/s with 0.01 Hz/s resolution needs 4 GB of memory.

### Stepped plan

The stepped plan exists mainly to reduce memory use. Its step between drift rates doubles every `T` trials,
where `T` is the number of time steps. This doubling matches the dedoppler smearing across channels, so the
stepped plan works well together with `apply_smearing_corr`.

Conceptually, the stepped plan resembles searching your data up to `T` drift trials, then repeatedly
decimating the input data by a factor of 2 ('frequency scrunching') and running the search again at higher
drift rates. This reduces the number of trials needed to `O(T log2(max_shift / T))`. The figure below compares
the optimal and stepped plans.

![optimal-vs-stepped](https://user-images.githubusercontent.com/713251/227719265-2553f687-aebc-4c83-a923-5e304fec601b.png)

Like the optimal plan, the stepped plan is cut at `max_dd` (and `min_dd`), so no hit lies outside the
requested drift-rate range.

### Hybrid plan

The step of the hybrid plan doubles whenever the drift rate does. It is one channel up to a drift of 4 channels per
time sample, two channels up to 8, four up to 16, and so on, so it is never more than half of the smearing width.
In GBT high-resolution data, a search up to 4 Hz/s has 279 trials, against 149 with the stepped plan. The plan is also cut
at `max_dd` and `min_dd`.

It is designed for the `jetsum` kernel. With `exact` smearing, `jetsum` builds the tracks above 2 channels per time
sample (about 0.3 Hz/s in the same data) from short pieces that neighbouring trials share, so it needs fewer sums for
more trials. The pieces follow a track less closely than its own `exact` mask does, which costs about 1% of the
S/N on average. Slower trials keep their own masks, as do all trials with `smearing: boxcar` or without the smearing
correction. Sharing needs a `jetsum` newer than 0.5.0. With an older one, the search works but is slower than it could be, and
logs a warning.

The other kernels sum every trial separately, so the extra trials cost them time and memory, and their default is the
stepped plan. The table compares the two
plans for one gulp of 2^20 channels at 10 Hz/s, measured as in the section on [speed](#speed), with a development version
of `jetsum`.

| Kernel | Boxcar widths | Time, `stepped` | Time, `hybrid` | Peak memory, `stepped` | Peak memory, `hybrid` |
|---|---|---|---|---|---|
| `jetsum` | 1 | 32 ms | 21 ms | 659 MiB | 723 MiB |
| `jetsum` | 6 | 41 ms | 36 ms | 729 MiB | 541 MiB |
| `ddsk` | 1 | 28 ms | 48 ms | 1675 MiB | 3035 MiB |
| `ddsk` | 6 | 85 ms | 152 ms | 1675 MiB | 3035 MiB |

To compare sensitivity, we injected 1800 tones of S/N 60 before smearing into simulated noise, at 60 drift rates up to 4 Hz/s, and searched for
them with `jetsum`, one boxcar width and a threshold of 10. The last column counts hits in 120 gulps of 2^20 channels
of noise alone. No such hit was brighter than S/N 6.9 with any plan.

| Plan | Tones recovered | Mean S/N relative to `optimal` | Hits in noise above S/N 6 |
|---|---|---|---|
| `stepped` | 95.3% | 0.966 | 42 |
| `hybrid` | 97.8% | 0.974 | 68 |
| `optimal` | 99.2% | 1 | 82 |

## Comparison to turboSETI

Hyperseti searches drift rates directly (with the `jetsum` ESAM kernel by default, or the brute-force `ddsk` and `dedoppler` kernels), whereas [turboSETI](https://github.com/UCBerkeleySETI/turbo_seti/)
uses a computationally efficient [Taylor tree](https://ui.adsabs.harvard.edu/abs/1974A&AS...15..367T). That
efficiency sounds enticing, but the Taylor tree has two drawbacks:

1. The Taylor tree only searches drifts of up to `T` channels, where `T` is the number of time steps in the
spectrogram. To reach higher drift rates, you need to copy the data, apply a manual dedoppler correction, and
then run the Taylor tree algorithm again. These extra memory operations can easily wipe out the computational
savings, particularly at high drift rates.
2. The Taylor tree reuses precomputed sums to lower its computational cost, and these sums are not
optimal for all drift rates. As a result, it does not recover all the power at many drift rates, and the
fraction of power lost grows as the number of time steps increases
([JLM+21](https://ui.adsabs.harvard.edu/abs/2021AJ....161...55M/abstract)).

With the default `jetsum` kernel, hyperseti uses ESAM to reuse shared sub-band sums like a Taylor tree
without its power-of-two time padding, drift-rate ceiling, or power loss, while evaluating multiple boxcar
or Lorentzian widths without storing a dedoppler plane in GPU memory. The brute-force `ddsk` and `dedoppler`
kernels remain available when the full dedoppler plane is needed or for direct comparison.
