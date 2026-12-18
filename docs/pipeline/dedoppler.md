# Dedoppler

Hyperseti uses a brute-force dedoppler GPU kernel, which can also compute the 'DDSK' dedoppler spectral kurtosis (see below).

## DDSK Kernel

Following on from [technote #4](https://github.com/UCBerkeleySETI/hyperseti/blob/master/docs/technotes/04_sk_flag.md),
drifting tones cross frequency bins, so each bin will register a high kurtosis value. If a
tone had zero drift, in contrast, its constituent frequency bin would have a near-zero kurtosis value.

We can compute the SK estimator along different drift rates. Here's example with a time-varying signal and constant tone, with spectral kurtosis computed along different drift rate trials.

![image](https://user-images.githubusercontent.com/713251/115005455-751fa780-9eda-11eb-9456-c536ec47e54c.png)

Unlike regular dedoppler summation, the 'peak' is zero for the constant tone (low SK), and large for the varying SK. 
This gives us extra information 

The ['ddsk' kernel](https://github.com/UCBerkeleySETI/hyperseti/blob/master/hyperseti/kernels/dedoppler.py), short for 'de-dopplered spectral kurtosis', computes SK and regular dedoppler sum at the same time. A 'ddsk' column is added. For example, from a Voyager 1 run:

```
     drift_rate      f_start           snr  driftrate_idx  channel_idx  beam_idx  boxcar_size      ddsk  n_integration
6    -0.000000  8419.921871  48011.296875            0.0     524289.0       0.0          4.0  0.000373           16.0
8    -0.382660  8419.297025    447.540619           40.0     747930.0       0.0          4.0  0.385157           16.0
9    -0.382660  8419.274369     61.139175           40.0     756039.0       0.0          4.0  5.339909           16.0
7    -0.373093  8419.319360     59.822662           39.0     739936.0       0.0          4.0  4.278475           16.0
```

Here we have found:
* the DC bin (6) with a very low `ddsk` at zero drift.
* The carrier (8), with a ddsk < 1 (less than chi-squared expectation), meaning it's somewhat stable
* The two sidebands (9 and 7), which have high ddsk values, due to the modulation.

A bit of real-world testing will be important here to verify when it's useful. But the following should hold:
* 'drifting squiggles' due to unstable LOs will have high ddsk.
* local bright impulsive RFI will have high ddsk.
* stable drifting tones will have ddsk < 1
* really low values of ddsk probably mean it's local RFI (we would expect some scintillation?).


## Doppler smearing

If a narrowband signal drifts quickly, its power is smeared across several frequency channels within each
time step. The number of channels smeared in one time step is

```
N = t * drift_rate / Δf
```

where `t` is the length of a time step and `Δf` is the channel width. For example, a signal drifting at
10 Hz/s crosses 10 channels of 1 Hz width in a 1 s time step.

Smearing reduces the S/N of a single channel by a factor of about N. In incoherent searches (i.e. on power spectra),
summing N neighbouring channels recovers a factor of √N of that loss.

The `apply_smearing_corr=True` argument of `dedoppler()` applies this correction: for every drift-rate trial,
it sums the N channels a signal at that drift rate sweeps in one time step, scaled to keep the noise at unit
variance. It is on by default. On the Voyager 1 test file it raises the carrier from S/N 788 to 1064,
close to the ideal matched-filter value of about 1053.

## Boxcar trials and the smearing correction

[Boxcar trials](hitsearch.md#boxcar-trials-and-merging) (`config['pipeline']['n_boxcar'] > 1`) look for
signals wider than one channel. A boxcar along frequency commutes with the dedoppler shift-and-sum, so the
pipeline runs the dedoppler once per gulp and applies each boxcar to the dedoppler output, rather than
rerunning the dedoppler for every width. The width boxcar (B channels) and the smearing boxcar (S channels
for that drift row) are applied as one filter, their convolution: a trapezoid with weights
min(k + 1, B, S, L - k) over L = B + S - 1 channels. The filtered sum is divided by the square root of the
sum of squared weights, so white noise keeps unit variance and S/N stays calibrated for any combination of
boxcar width and smearing (near band edges, only the in-band weights count). A single CUDA kernel
(`kernels.smear_corr`) does this; `dedoppler.apply_matched_filter()` is the entry point and
`filter.boxcar_smear_sumsq()` gives the normalisation.

The DDSK plane is computed on the unfiltered data, so `ddsk` doesn't depend on the boxcar width.
`dedoppler.apply_boxcar_drift` is a slower Python version of the smearing correction alone, kept for
comparison.

## Drift-rate grid

A drift path is defined by its total channel shift `s` between the centres of the first and last time
samples, which are `(N_time - 1) * t` apart. At timestep `i` the path is offset by
`round(s * i / (N_time - 1))` channels, rounded half away from zero, so every integer `s` ends on a distinct
channel and the reported drift rate is the slope of the path that was summed. The drift-rate step is
therefore

```
dd = df / ((N_time - 1) * t)
```

as in bliss (the Taylor-tree codes use their padded time length instead). One helper,
`dedoppler.drift_offsets()`, defines the path for the dedoppler, blanking, hit-feature and plotting code.
Time is not padded to a power of two: that is a Taylor-tree requirement, and a brute-force search doesn't
need it. Drift rates are still quantised to the grid: on Voyager 1 the carrier is reported at
-0.3674 Hz/s (bliss: -0.3674; a fit to the data gives -0.372).

## Drift rate plans

The brute-force dedoppler kernel used in hyperseti allows for any set of drift rates to be searched -- they do not have to be uniformly spaced. There are currently two drift rate plans that can be used: `'optimal'` or `'stepped'`. We recommend `'stepped'` for searches and `'optimal'` for follow-up.

### Optimal plan

In the optimal plan, the drift rate step is set to the dedoppler resolution. The smallest step possible in the dedoppler search is for a signal that drifts across one channel between the first and last time samples; that is:

```
dd = df / ((N_time - 1) * t)
```

where `dd` is the dedoppler resolution in Hz/s, `df` is the frequency resolution in Hz, and `(N_time - 1) * t` is the time between the first and last samples (see [drift-rate grid](#drift-rate-grid)). For example, for a 5-minute (300 s) observation with 3 Hz channel resolution, the dedoppler resolution is about 0.01 Hz/s. 

The optimal plan searches every possible dedoppler trial up to `max_dd` (in Hz/s), so the number of trials required (`N_dd`) is:


```
N_dd = max_dedopp / dd
```

For example, a search up to 10 Hz/s with 0.01 Hz/s resolution requires 1000 trials. The memory required to store an array with `N_dd` trials and `N_chan` channels in float32 data is `N_dd x N_chan x 4` bytes. If reading 2^20 (~1 million) channels per gulp, 4 GB of memory is required to search up to 10 Hz/s with 0.01 Hz/s resolution. 

### Stepped plan

The stepped plan is motivated primarily to reduce memory usage. In the stepped plan, the step between drift rates doubles every `T` trials, where `T` is the number of timesteps. This doubling matches up with dedoppler smearing across channels, so works well in tandem with `apply_smearing_corr`. 
 
The stepped plan is conceptually similar to searching your data up to `T` drift trials, then iteratively decimating the input data by a factor of 2 (aka 'frequency scrunching') and running the search again at higher drift rates. The number of trials needed is decreased to `O(T log2(max_shift / T))`.

![optimal-vs-stepped](https://user-images.githubusercontent.com/713251/227719265-2553f687-aebc-4c83-a923-5e304fec601b.png)

The stepped plan is cut at `max_dd` (and `min_dd`), like the optimal plan, so no hit lies outside the
requested drift-rate range.

## Comparison to turboSETI

Hyperseti uses a brute force dedoppler algorithm, whereas [turboSETI](https://github.com/UCBerkeleySETI/turbo_seti/) uses a computationally efficient [Taylor tree](https://ui.adsabs.harvard.edu/abs/1974A&AS...15..367T). While 'computationally efficient' sounds enticing, the Taylor tree has two drawbacks:

1) The Taylor tree only searches up drifts corresponding to `T` channels, where T is the number of timesteps in the spectrogram. To get to higher driftrates, you need to copy the data, apply a manual
dedoppler correction, and then run the Taylor tree algorithm again. This means many memory operations and can easily wipe out any computational savings (particularly for high drift rates). 
2) The Taylor tree reuses precomputed sums to lower its computational cost, and these sums are not
optimal for all drift rates. As a result, not all power is recovered for many drift rates; as the number of timesteps increases the 'lost' power fraction increases [JLM+21](https://ui.adsabs.harvard.edu/abs/2021AJ....161...55M/abstract).

GPUs are particularly good at brute-force algorithms, as they can parallelize across drift-rate trials. The hyperseti dedoppler kernel is very fast, and we argue that other bottlenecks such as disk I/O and peak finding algorithms are more deserving of optimization efforts. 
