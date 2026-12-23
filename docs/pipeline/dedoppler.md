# Dedoppler

Hyperseti searches for drifting signals with a brute-force dedoppler kernel that runs on the GPU. The same kernel
can also compute the dedoppler spectral kurtosis (DDSK), which the next section describes. A third kernel,
`jetsum`, searches drift rates and boxcar widths together; the section on the
[jetsum kernel](#jetsum-kernel) describes it.

```mermaid
flowchart TD
    gulp(["<b>Preprocessed gulp</b><br/>(T, B, F) in S/N units"])

    subgraph dd_stage ["1. Drift-rate search (once per gulp)"]
        direction TB
        plan["<b>Drift-rate plan</b><br/>'optimal' (uniform Δḟ) or 'stepped' (doubling every T trials)"]
        kernel{"dedoppler.kernel"}
        dd_sum["<b>GPU dedoppler kernel</b><br/>shift-and-sum along round(s · i / (N_time − 1))"]
        dd_sk["<b>GPU DDSK kernel</b><br/>shift-and-sum + path spectral kurtosis"]
        plane["<b>dedopp_raw</b><br/>shape (N_dd, B, F)"]
        sk_plane["<b>dedopp_sk</b><br/><i>unfiltered path SK plane</i>"]
        plan --> kernel
        kernel -->|"'dedoppler'"| dd_sum --> plane
        kernel -->|"'ddsk'"| dd_sk --> plane
        dd_sk -.-> sk_plane
    end

    js["<b>jetsum search</b><br/>all drift rates, smearing and boxcar widths together;<br/>no dedoppler plane"]

    subgraph mf_stage ["2. Matched filter (per boxcar width B = 1, 2, 4, …)"]
        direction TB
        filt_chk{"B > 1 or<br/>apply_smearing_corr?"}
        sc["<b>CUDA smear_corr</b><br/>convolve width B with drift-row smearing S<br/>trapezoidal filter (L = B + S − 1), unit-variance norm"]
        raw["<b>Use dedopp_raw directly</b><br/>(B = 1, smearing off)"]
        filt_chk -->|"Yes"| sc
        filt_chk -->|"No"| raw
    end

    hs_in(["<b>To Hitsearch</b><br/>max-reduced (B, F) S/N, driftrate_idx & optional ddsk"])

    gulp --> plan
    kernel -->|"'jetsum'"| js --> hs_in
    plane --> filt_chk
    sc --> hs_in
    raw --> hs_in
    sk_plane -.->|"sampled at hit peak"| hs_in

    classDef io fill:#f5ebe0,stroke:#834b26,stroke-width:1.5px,color:#332e31
    classDef stage fill:#fdf6ec,stroke:#a55a27,stroke-width:1.5px,color:#332e31
    classDef opt fill:#fffaf5,stroke:#a3948f,stroke-width:1.5px,stroke-dasharray:5 3,color:#332e31
    classDef decision fill:#fef3dc,stroke:#c27829,stroke-width:1.5px,color:#332e31

    class gulp,hs_in io
    class plan,dd_sum,dd_sk,plane,sc,raw,js stage
    class sk_plane opt
    class kernel,filt_chk decision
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
it sums the N channels a signal at that drift rate sweeps in one time step, scaled to keep the noise at unit
variance. It is on by default. On the Voyager 1 test file it raises the carrier from S/N 788 to 1064,
close to the ideal matched-filter value of about 1053.

## Boxcar trials and the smearing correction

[Boxcar trials](hitsearch.md#boxcar-trials-and-merging) (`hitsearch.boxcar_search`) look for
signals wider than one channel. A boxcar along frequency commutes with the dedoppler shift-and-sum, so the
pipeline runs the dedoppler once per gulp and applies each boxcar to the dedoppler output, rather than
rerunning the dedoppler for every width. The width boxcar (B channels) and the smearing boxcar (S channels
for that drift row) are applied as one filter, their convolution: a trapezoid with weights
min(k + 1, B, S, L - k) over L = B + S - 1 channels. The filtered sum is divided by the square root of the
sum of squared weights, so white noise keeps unit variance and S/N stays calibrated for any combination of
boxcar width and smearing. Near band edges, only the in-band weights count. A single CUDA kernel
(`kernels.smear_corr`) does this; `dedoppler.apply_matched_filter()` is the entry point and
`filter.boxcar_smear_sumsq()` gives the normalization.

The DDSK plane is computed on the unfiltered data, so `ddsk` doesn't depend on the boxcar width.
`dedoppler.apply_boxcar_drift` is a slower Python version of the smearing correction alone, kept for
comparison.

## Jetsum kernel

The `ddsk` and `dedoppler` kernels store the dedoppler plane, then filter it and search it for peaks once per
boxcar width. With `dedoppler.kernel: jetsum`, one search covers every drift rate and boxcar width, with the
smearing correction included, and returns the best drift rate and width for each channel. It never stores the
dedoppler plane. The search uses [jetsum](https://github.com/telegraphic/ESAM), a GPU implementation of the
ESAM algorithm, which [technote 21](../technotes/21_esam.md) introduces.
[Technote 24](../technotes/24_jetsum_kernel.md) explains the search in detail and gives the measurements.
jetsum is not on PyPI, so install it from GitHub:

```bash
pip install git+https://github.com/telegraphic/ESAM
```

The repository's pixi `gpu` environment already includes it. This config searches for signals of 1 to 32
channels in width, corrected for smearing:

```yaml
dedoppler:
  kernel: jetsum
  apply_smearing_corr: true
hitsearch:
  boxcar_search:
    enabled: true
    n_trials: 6
```

On the command line, the same search is `findET <file> --kernel jetsum --n-boxcar 6`.

The drift-rate grid, the drift-rate plans, peak finding, iterative blanking and the hit table are the same as
for the other kernels. The `ddsk` column is filled in too, but only at the hits.

### Smearing options

`dedoppler.jetsum.smearing` sets how the search corrects for smearing when `apply_smearing_corr` is true:

* `exact` (the default) sums the channels that the drifting tone crosses in each integration.
* `boxcar` is the correction of the other kernels, a boxcar as wide as the drift in one integration. In a
  search without boxcar trials and with a single blanking pass, it gives the same hits as `ddsk`.

The two are close in sensitivity. For tones of S/N 100 injected at 79 drift rates, the S/N with `exact` averaged 0.7%
higher than with `boxcar`, and ranged from 11% lower to 16% higher depending on the drift rate. With four
boxcar widths the average gain was 0.2%, and the range was 6% lower to 4% higher.

### Choice of the best trial

Without boxcar trials, the best drift rate for a channel is the one with the highest S/N divided by √S, where S
is the number of smeared channels. This is the rule that the other kernels use. It stops a filter that is much
wider than the signal from winning at the wrong drift rate.

A search with boxcar trials makes two passes over the drift rates. The first is one channel wide and uses the
rule above, so that a narrow signal next to a wide one is still found. The second covers all widths, and
chooses the drift rate and width with the highest S/N. If the widest boxcar wins, the signal may be wider still,
and S/N alone would favour drift rates with more smearing. For those hits only, the drift rate is chosen again
with the first rule. The hits of both passes are then merged as in any other boxcar search.

Because only the best width in each channel is kept, a boxcar search with `jetsum` returns a different set of
hits from `ddsk` where broadband interference is strong. In the L-band gulp we tested, it returned fewer. In an
injection test with tones and signals 12 and 60 Hz wide, `jetsum` recovered at least as many signals as `ddsk`
at every width and drift rate.

### Speed

The table gives the median time to search one gulp of 2^20 channels and 16 time samples of the Voyager 1 file
once, including peak finding but not preprocessing. The threshold was 20, and the GPU was otherwise idle.

| `max_dd` | Boxcar widths | `ddsk` | `jetsum` |
|---|---|---|---|
| 4 Hz/s | 1 | 24 ms | 22 ms |
| 4 Hz/s | 6 | 95 ms | 46 ms |
| 4 Hz/s | 10 | 357 ms | 55 ms |
| 10 Hz/s | 1 | 31 ms | 31 ms |
| 10 Hz/s | 2 | 47 ms | 61 ms |
| 10 Hz/s | 4 | 80 ms | 62 ms |
| 10 Hz/s | 6 | 123 ms | 64 ms |
| 10 Hz/s | 10 | 462 ms | 73 ms |

The gain comes from the boxcar trials: `jetsum` is slower with two widths, and faster from four. The
section on GPU memory below compares how much memory the kernels need.

jetsum plans its sums once for each gulp size. `dedoppler.jetsum.planner: estimate` (the default) plans in
about 50 ms. `measure` and `patient` time several plans on the GPU first, which can take a few seconds, and the
run times differed by 10 to 30% in our tests, so they are only worthwhile for long searches.

### GPU memory and boxcar trials

Adding boxcar widths does not raise the memory that `dedoppler` and `ddsk` need. They store the dedoppler plane once and
filter it for one width at a time. `jetsum` stores no plane; its memory rises once when boxcar trials are switched on, and
hardly changes with the number of widths after that.

The table gives the largest amount of GPU memory in use during the search of one gulp, with one beam and 16 time
samples (`python benchmarks/search_kernels.py --n-run 0`). It includes the gulp itself. CuPy keeps freed blocks for
reuse, so `nvidia-smi` shows about 50 to 350 MiB more, plus about 200 MiB for CUDA.

| Channels per gulp | `max_dd` | `dedoppler`, any widths | `ddsk`, any widths | `jetsum`, 1 width | `jetsum`, 2 to 10 widths |
|---|---|---|---|---|---|
| 2^18 | 4 Hz/s | 182 MiB | 331 MiB | 198 MiB | 368 MiB |
| 2^18 | 10 Hz/s | 226 MiB | 419 MiB | 248 MiB | 468 MiB |
| 2^20 | 4 Hz/s | 727 MiB | 1323 MiB | 431 MiB | 474 MiB |
| 2^20 | 10 Hz/s | 903 MiB | 1675 MiB | 431 MiB | 574 MiB |

To estimate other cases:

* `ddsk` needs about `8 × N_drift × N_beam × N_chan` bytes, and `dedoppler` half of that. The `stepped` plan keeps `N_drift`
  small: at 4 Hz/s and 2^18 channels, the `optimal` plan raised `ddsk` from 331 to 1599 MiB, and `jetsum` with 10 widths from
  368 to 444 MiB.
* `jetsum` searches a block of channels in one beam at a time, so its buffers grow little with the gulp size and the number of beams. With
  4 beams at 4 Hz/s and 2^18 channels, `ddsk` used 1316 MiB and `jetsum` with 10 widths used 467 MiB.
* Comb blanking needs the dedoppler plane. In a gulp whose hits look like a comb, `jetsum` computes the `ddsk` plane as
  well, and then uses more memory than `ddsk` alone: 2130 against 1690 MiB at 10 Hz/s and 2^20 channels. Allow for this
  when `hitsearch.comb_blanking` is on, as it is by default.

If a search runs out of memory, reduce `pipeline.gulp_size` or `dedoppler.max_dd`. Reducing `n_trials` does not
help, unless it turns boxcar trials off altogether with `jetsum`.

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
`dedoppler.drift_offsets()`, defines the path for the dedoppler, blanking, hit-feature and plotting code.
Time is not padded to a power of two: that is a Taylor-tree requirement, and a brute-force search doesn't
need it. Drift rates are still quantized to the grid: on Voyager 1 the carrier is reported at
-0.3674 Hz/s, the same as bliss reports, whereas a fit to the data gives -0.372 Hz/s.

## Drift-rate plans

The brute-force dedoppler kernel in hyperseti can search any set of drift rates; they do not have to be
uniformly spaced. Two drift-rate plans are currently available, `'optimal'` and `'stepped'`. We recommend
`'stepped'` for searches and `'optimal'` for follow-up.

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

## Comparison to turboSETI

Hyperseti uses a brute-force dedoppler algorithm, whereas [turboSETI](https://github.com/UCBerkeleySETI/turbo_seti/)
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

GPUs are particularly good at brute-force algorithms, because they can parallelize across drift-rate trials.
The hyperseti dedoppler kernel is very fast, and we argue that other bottlenecks, such as disk I/O and peak
finding algorithms, are more deserving of optimization effort.
