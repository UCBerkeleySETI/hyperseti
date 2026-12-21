# hyperseti pipeline config reference

The source of truth is `hyperseti/config_schema.yml` in the installed package. Check a config
with `hyperseti_check_config <config.yaml or preset> [--changed-only]` (exit status 1 if
invalid), or in Python with `hyperseti.resolve_config(...)`, which raises `ValueError`
listing every problem. Unknown keys are always errors.

Ways to build a config:

```python
hyperseti.default_config('gbt', max_dd=4.0)            # preset plus flat overrides
hyperseti.resolve_config('my_config.yaml', threshold=15) # YAML path, dict, preset name or None
hyperseti.CONFIG_PRESETS['cadence']                      # full config of a preset
```

A dict or YAML file only needs the keys that differ from the defaults. Shorthands are
accepted: `sk_flag: true`, `bandpass: moving_average`, `blank_edges: 32`,
`blank_extrema: 30`, `screening: gbt_seticore2`, `iterative_blanking: false`.

## Flat overrides

These names work as keyword arguments to `find_et`, `default_config` and `resolve_config`:
`max_dd, min_dd, plan, kernel, apply_smearing_corr, threshold, min_fdistance, gulp_size,
n_overlap, n_boxcar, merge_boxcar_trials, noise_model`, plus the shorthands
`bandpass, poly_fit, noise, dc_spike, sk_flag, block_sk, blank_edges, n_blank, screening`.
`None` clears `min_dd`, `min_fdistance`, `bandpass` and `screening`; for other names it
keeps the configured value.

## preprocess

| Key | Default | Meaning |
|---|---|---|
| `dc_spike.enabled` | `auto` | Replace the DC bin of each coarse channel; `auto` does so when `nfpc` is known |
| `dc_spike.n_chan`, `n_avg` | 1, 4 | Channels replaced; neighbours averaged on each side |
| `sk_flag.enabled` | true | Spectral-kurtosis flagging before normalisation (needs n_time >= 2) |
| `sk_flag.n_sigma_upper`, `n_sigma_lower` | 10, 10 | Thresholds in sigma of log2(SK); `n_sigma` sets both |
| `normalize` | true | Convert to S/N units using the bandpass and noise model |
| `bandpass.method` | `moving_median` | `moving_median`, `moving_average`, `poly` or null (none) |
| `bandpass.n_points` | 10000 | Samples per moving window; window = ceil(n_points / n_time) channels |
| `bandpass.window_size` | null | Window in channels; overrides `n_points` |
| `bandpass.poly_order` | 0 | Degree for `poly` |
| `noise_model` | `mad` | `mad` (median, 1.4826 x MAD) or `std` |
| `blank_edges.n_chan` | 32 | Channels blanked at each coarse-channel edge (0 disables) |
| `blank_edges.mode` | `coarse` | `coarse` or `gulp` (every gulp edge) |
| `blank_extrema.enabled`, `threshold` | false, null | Zero samples above this S/N before the search |
| `block_sk.enabled` | false | Add `blk_sk` and `in_bb_segment` columns (broadband RFI) |

## dedoppler

| Key | Default | Meaning |
|---|---|---|
| `kernel` | `ddsk` | `ddsk` also computes drift-path spectral kurtosis (`ddsk` column); `dedoppler` is sum only |
| `max_dd` | 10.0 | Largest drift rate searched, Hz/s |
| `min_dd` | null | Smallest drift rate; null means -max_dd |
| `apply_smearing_corr` | true | Recover S/N lost to drift within one integration |
| `plan` | `stepped` | `stepped` halves drift resolution per octave (less memory); `optimal` searches every step |

## hitsearch

| Key | Default | Meaning |
|---|---|---|
| `threshold` | 20.0 | Minimum S/N |
| `min_fdistance` | null | Minimum channel spacing between hits; null means the channels spanned at `max_dd` |

## pipeline

| Key | Default | Meaning |
|---|---|---|
| `gulp_size` | `auto` | Channels per gulp; `auto` is min(nfpc // 4, 2**18) when nfpc is known |
| `n_overlap` | `auto` | Channel overlap between gulps inside a coarse channel |
| `n_boxcar` | 1 | Boxcar trials of width 1, 2, 4, ... 2**(n_boxcar-1) channels |
| `merge_boxcar_trials` | true | Merge hits found by several boxcars |
| `iterative_blanking.enabled`, `max_iter`, `padding` | true, 4, 8 | Blank found hits and search again |

## screening

| Key | Default | Meaning |
|---|---|---|
| `enabled` | false | Apply rules to the hits |
| `rules` | null | `gbt_seticore2`, `multibeam`, a YAML path, a dict or a list of these |
| `telescope` | null | Override the header `telescope_id` |
| `drop` | false | Drop failing hits instead of marking them (`screen_pass`, `screen_flags`) |

## output

| Key | Default | Meaning |
|---|---|---|
| `barycentric` | true | Barycentric `Corrected_Frequency` in .dat output |
| `telescope` | null | Telescope override for the barycentric correction |
| `stamps.padding`, `stamps.normalized` | 40, false | Stamp cutout settings |

## Presets

| Preset | Changes from the defaults above |
|---|---|
| `standard` | none |
| `cadence` | `block_sk.enabled: true`, `plan: optimal` |
| `gbt` | as `cadence`, plus `screening: {enabled: true, rules: gbt_seticore2, drop: false}` |
| `wideband` | `n_boxcar: 10` |
