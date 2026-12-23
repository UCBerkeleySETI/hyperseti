# Dedoppler

Hyperseti searches for drifting signals with a brute-force dedoppler kernel that runs on the GPU. The same kernel
can also compute the dedoppler spectral kurtosis (DDSK), which the next section describes.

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
    plane --> filt_chk
    sc --> hs_in
    raw --> hs_in
    sk_plane -.->|"sampled at hit peak"| hs_in

    classDef io fill:#f5ebe0,stroke:#834b26,stroke-width:1.5px,color:#332e31
    classDef stage fill:#fdf6ec,stroke:#a55a27,stroke-width:1.5px,color:#332e31
    classDef opt fill:#fffaf5,stroke:#a3948f,stroke-width:1.5px,stroke-dasharray:5 3,color:#332e31
    classDef decision fill:#fef3dc,stroke:#c27829,stroke-width:1.5px,color:#332e31

    class gulp,hs_in io
    class plan,dd_sum,dd_sk,plane,sc,raw stage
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
