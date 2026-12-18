# Injection-recovery and sensitivity

A search is only as useful as what it can find. `hyperseti.injection` injects synthetic narrowband signals
of known S/N, drift rate and width into data, runs the pipeline on it, and reports which signals came back and
how accurately. Run it whenever you change the pipeline config, to measure completeness against S/N and drift
rate for that config. It also turns an S/N threshold into a minimum detectable flux density and transmitter
power.

## Injecting signals

`inject_signals` adds linearly drifting signals to a `(time, beam_id, frequency)` DataArray, held in NumPy or
CuPy, and returns a new DataArray. The input is not modified unless you pass `inplace=True`.

```python
from hyperseti.injection import make_background, inject_signals

bg = make_background(n_chan=2**16, seed=1)      # GBT-like chi-squared noise, 16 x 18.25 s, 2.79 Hz
signals = [
    {'f_start': 1499.95, 'drift_rate': 0.25, 'snr': 30},                     # MHz, Hz/s
    {'channel': 40000.3, 'drift_rate': -1.0, 'snr': 50, 'width': 10.0,       # width in Hz
     'profile': 'gaussian', 'beam': 0},
]
data, table = inject_signals(bg, signals, return_table=True)
```

Each signal takes a start frequency (`f_start` in MHz, or `channel`, fractional allowed), a drift rate in Hz/s,
a target S/N, a width (`width` in Hz or `width_chans`; 0 puts all the power in one channel) with a `'box'` or
`'gaussian'` profile, and a beam. `make_background` builds pure-noise data with chi-squared or Gaussian
statistics; its defaults match the Breakthrough Listen high-resolution GBT product.

The target S/N uses hyperseti's definition: the dedoppler path sum of normalised data divided by
`sqrt(N_time)`. A signal that adds amplitude `A`, in units of the per-pixel noise σ, to one channel in each
timestep has S/N `A·sqrt(N_time)`. The injected power per timestep, summed over channels, is therefore
`snr·σ/sqrt(N_time)`. σ comes from `estimate_noise`, which takes 1.4826 times the median absolute deviation of
differences between consecutive timesteps, divided by `sqrt(2)`. Differencing removes the bandpass, and the
median ignores sparse interference and signals. You can pass `noise_std` instead.

The signal centre follows hyperseti's drift convention: it moves by `drift_rate·tsamp/foff` channels per
timestep. By default (`smear=True`) each timestep's power is spread over the channels the signal sweeps
during the integration, as for a real tone, so a fast-drifting signal is recovered at less than its injected
S/N. With `smear=False` and `width=0`, a signal with an on-grid drift rate occupies exactly the pixels that a
dedoppler trial sums.

## Running an injection-recovery test

```python
from hyperseti.injection import injection_recovery, recovery_summary, plot_recovery

config = {
    'preprocess': {'normalize': True, 'sk_flag': True, 'bandpass': 'moving_average', 'noise': 'std'},
    'dedoppler': {'kernel': 'dedoppler', 'max_dd': 4.0, 'plan': 'stepped'},
    'hitsearch': {'threshold': 10.0},
    'pipeline': {'n_boxcar': 1, 'n_blank': 1},
}
df = injection_recovery(config, snr=[5, 10, 15, 20, 30, 50], drift_rate=[0, 0.5, 2.0, -4.0],
                        width=[0], n_per_cell=20, seed=42)
print(recovery_summary(df, by=['snr', 'drift_rate']))
fig, ax = plot_recovery(df, x='snr', by='drift_rate')
```

`injection_recovery` builds the grid `snr × drift_rate × width` with `n_per_cell` signals in each cell. It
places the signals in slots spaced further apart than both the largest drift span and the hit search's
exclusion zone (`min_fdistance`), and away from gulp edges. It shuffles them, so position in the band does
not depend on the grid parameters. All signals in a batch go into one background and one `find_et` run. By
default each batch gets fresh noise from `make_background`. Pass `background=` (a DataArray or a list) to
inject into real data instead; backgrounds are reused if the grid needs more than one batch.

The number of signals per batch is also limited by their total power. With `noise: 'std'`, the pipeline's
noise estimate is the RMS of all pixels, signals included, and a signal of S/N `s` adds `s²/N_time` to the
summed variance. Batches are sized so that this inflates the variance by at most `max_noise_bias` (1 %). With
`noise: 'mad'` the limit is not needed and is not applied.

The returned DataFrame has one row per injection. It gives the injected `f_start`, `channel`, `snr`,
`drift_rate`, `width` and `beam`, and a `recovered` flag. For recovered signals it adds the hit's
`rec_f_start`, `rec_drift_rate`, `rec_snr` and `rec_boxcar_size`, and the errors `f_err_hz`, `f_mid_err_hz`,
`drift_err` and `snr_ratio`. `df.attrs` records the number of batches and the number of hits that matched no
injection (`n_unmatched_hits`), which in pure noise counts false positives. `recovery_summary` gives
completeness per cell with a Wilson interval, and median S/N ratio and errors. `plot_recovery` plots
completeness against one parameter and returns `(fig, ax)`.

Pass a complete config. The test measures what that config recovers, and pipeline defaults can change between
versions.

## How matching works

A hit matches an injection in the same beam when both conditions hold:

* **Frequency.** The two drift paths agree at mid-path to within `freq_chans` channels (default 2) plus
  half the signal width. Mid-path frequency is `f_start + drift_rate·(N_time − 1)·tsamp/2`. Comparing there
  rather than at `f_start` keeps a hit whose drift rate is slightly off, as from the coarse `stepped` plan,
  inside the tolerance.
* **Drift rate.** `|drift_hit − drift_inj|` is at most the larger of `drift_steps` drift-grid steps
  (default 2) and `drift_frac·|drift_inj|` (default 0.1).

Injections are taken in descending S/N, and each takes the strongest unclaimed matching hit. Change the
tolerances with `match_tol={'freq_chans': ..., 'drift_steps': ..., 'drift_frac': ...}`.

## Sensitivity

`min_flux_density` implements the narrowband form of Enriquez et al. (2017, ApJ 849, 104, eq. 4):

```
S_min = S/N_min · (SEFD / δν_t) · sqrt(δν / (n_pol · t_obs))
```

Here δν is the channel width, δν_t the transmitted signal bandwidth and t_obs the integration time. The
form assumes that the signal is no wider than a channel (δν_t ≤ δν) and stays in one channel for the whole
observation, so drift smearing is ignored. With the default `signal_bw = δν_t = 1 Hz` this is the expression
quoted in Breakthrough Listen papers, `S/N_min · SEFD · sqrt(δν / (n_pol · t_obs))`. For S/N 25, an SEFD of
10 Jy, 3 Hz channels, 300 s and two polarisations it gives about 17 Jy. Set `signal_bw` to the channel width
to get the flux density of a signal that fills one channel.

`min_eirp` gives `EIRP_min = 4π d² · δν_t · S_min`. The product `δν_t · S_min` is the signal's integrated
flux, so EIRP_min does not depend on the assumed δν_t. `sensitivity` takes δν and
`t_obs = N_time · tsamp` from a DataArray:

```python
from astropy import units as u
from hyperseti.injection import sensitivity

s = sensitivity(bg, snr_min=10, sefd=10 * u.Jy, distance=50 * u.pc)
s['s_min'], s['eirp_min']
```

These numbers assume a signal at full S/N. Run an injection-recovery test to see how completeness falls with
drift rate and width for your config.
