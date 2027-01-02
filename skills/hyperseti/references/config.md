# hyperseti pipeline config reference

The source of truth is `hyperseti/config/config_schema.yml` in the installed package. Check a config
with `hyperseti_check_config <config.yaml or preset> [--changed-only]` (exit status 1 if
invalid; `--explain KEY` describes one option, `--template` prints a commented config), or
in Python with `hyperseti.resolve_config(...)`, which raises `ValueError` listing every
problem. Unknown keys are always errors. `hyperseti.config.config_warnings(cfg)` lists
settings that would have no effect.

Sections are listed in pipeline order, and so are the steps inside them. Every optional step
has an `enabled` key. A step with alternative algorithms (`preprocess.flagging`,
`preprocess.normalize.bandpass`) has a `method` key and one options block per method, named
after it; only the selected block is used.

Values worked out from the data or file header are written `auto`; `null` is accepted for
them as an alias. Elsewhere `null` means 'none'.

Ways to build a config:

```python
hyperseti.default_config('gbt', max_dd=4.0)            # preset plus flat overrides
hyperseti.resolve_config('my_config.yaml', threshold=15) # YAML path, dict, preset name or None
hyperseti.CONFIG_PRESETS['cadence']                      # full config of a preset
hyperseti.resolve_config('gbt', set_values={'dedoppler.plan': 'stepped'})  # any key by dotted path
```

A dict or YAML file only needs the keys that differ from the defaults. Shorthands are
accepted: `flagging: false`, `normalize: false`, `bandpass: moving_average` (under
`normalize`), `preflag: {edges: 32}`, `blank_extrema: 30`, `boxcar_search: true`,
`iterative_blanking: false`, `stamps: true`, `screening: gbt_seticore2`, and
`flagging.sk.n_sigma` (sets both SK thresholds).

Older keys (hyperseti 1.x, and 2.0 development builds: `sk_flag`, `preprocess.bandpass`,
`noise_model`, `blank_edges`, `pipeline.n_boxcar`, `hitsearch.boxcar_search`, `merge_boxcar_trials`,
`pipeline.iterative_blanking`, `output.barycentric`, `*.telescope`, `*.nfpc`, ...) still
work with a `DeprecationWarning` that names the new key.

## Flat overrides

These names work as keyword arguments to `find_et`, `default_config`, and `resolve_config`:
`max_dd, min_dd, plan, kernel, apply_smearing_corr, threshold, min_fdistance,
merge_duplicates, gulp_size, n_overlap, n_boxcar, merge_boxcar_trials, noise_model,
rest_frame, telescope, nfpc`, plus the shorthands `bandpass, poly_fit, noise, dc_spike,
sk_flag, flagging, normalize, block_sk, blk_sk, blank_edges, blank_extrema, boxcar_search,
n_blank, iterative_blanking, comb_blanking, classification, stamps, screening`.
`None` resets `min_dd` and `min_fdistance` to `auto` and clears `bandpass`, `classification`,
and `screening`; for other names it keeps the configured value. To set any other option, pass
`set_values={'section.key': value}` (applied after the flat overrides), or
`--set section.key=value` to `findET` and `hyperseti_check_config`.

## pipeline

| Key | Default | Meaning |
|---|---|---|
| `gulp_size` | `auto` | Channels per gulp; `auto` is min(nfpc // 4, 2**18) when nfpc is known |
| `n_overlap` | `auto` | Channel overlap between gulps inside a coarse channel |

## observation

| Key | Default | Meaning |
|---|---|---|
| `telescope` | `auto` | Telescope name or sigproc ID, for screening rules and the `.dat` barycentric correction |
| `nfpc` | `auto` | Fine channels per coarse channel, for gulp planning, DC spike removal, and edge preflags |

## preprocess (in this order)

| Key | Default | Meaning |
|---|---|---|
| `preflag.enabled` | true | Flag channels known to be bad: left out of the statistics, then zeroed |
| `preflag.edges.n_chan`, `mode` | 32, `coarse` | Channels at each coarse-channel edge (`gulp`: every gulp edge); 0 for none |
| `preflag.file` | null | Flag file(s) of known-bad ranges: bundled `gbt_known_rfi` (seticore2's four GBT reject bands), or YAML `{ranges: [...]}` / CSV `f_lo,f_hi,name` paths; a list for several |
| `preflag.ranges` | `[]` | Inline known-bad ranges `[{f_lo: MHz, f_hi: MHz, name: str}]`; channels overlapping them are flagged and zeroed |
| `dc_spike.enabled` | `auto` | Replace the DC bin of each coarse channel; `auto` does so when `nfpc` is known |
| `dc_spike.n_chan`, `padding`, `n_avg`, `dc_bin` | `auto`, 2, 4, `auto` | Channels replaced (`auto`: adaptive leakage extent); extra padding per side; neighbours averaged per side; DC bin (`nfpc // 2`) |
| `flagging.enabled` | true | Flag channels out of the normalization statistics (needs `normalize`) |
| `flagging.method` | `sk` | `sk`, `iqrm`, `sumthreshold`, or a list (flags combined). `sk` and `iqrm` need >= 2 time steps |
| `flagging.padding` | 1 | Channels added to each side of every flag |
| `flagging.action` | `mask` | Flags only change the statistics, not the data |
| `flagging.max_flag_frac` | 0.6 | Maximum allowed gulp flagged fraction (0–1), excluding preflags; gulps/beams above this skip dedoppler and hitsearch (`null` disables) |
| `flagging.sk.n_sigma_upper`, `n_sigma_lower` | 10, 10 | Thresholds in sigma of log2(SK) |
| `flagging.sk.flag_upper`, `flag_lower` | true, true | Flag high SK (impulsive) / low SK (steady tones) |
| `flagging.iqrm.statistic` | `sk` | IQRM (Morello et al. 2022) on `sk` (log2 SK, both tails) or `cv` (std / mean). Flags ~0.7% of pure noise per tail |
| `flagging.iqrm.radius`, `threshold` | `auto`, 3.0 | Largest lag (`auto`: n_chan // 10); Tukey threshold in sigma |
| `flagging.sumthreshold.axes` | `frequency` | SumThreshold (Offringa et al. 2010) windows across channels; `time` / `both` also flag slowly drifting signals |
| `flagging.sumthreshold.threshold`, `rho`, `window_sizes` | 6.0, 1.5, [1..32] | chi_M = threshold / rho ** log2(M), robust sigma |
| `flagging.sumthreshold.window_size`, `max_frac_chan` | `auto`, 0.5 | Moving-median bandpass window; flag a channel above this fraction of flagged samples |
| `normalize.enabled` | true | Convert to S/N units |
| `normalize.method` | `mad` | Noise estimator: `mad` (median, 1.4826 × MAD) or `std` |
| `normalize.noise_cap` | 1.1 | Most the noise scale of a gulp may exceed that of its quiet parts, so that crowded interference does not lower all S/N (null: no limit; for `mad` with a moving bandpass) |
| `normalize.bandpass.enabled` | true | Flatten the bandpass (false: a constant level per gulp) |
| `normalize.bandpass.method` | `moving_median` | `moving_median`, `moving_average`, or `poly` |
| `...bandpass.moving_median.n_points`, `window_size` | 10000, `auto` | Samples per window; window = ceil(n_points / n_time) channels |
| `...bandpass.moving_average.n_points`, `window_size`, `n_iter`, `clip_sigma` | 10000, `auto`, 3, 5.0 | As above, plus sigma clipping |
| `...bandpass.poly.order` | 0 | Polynomial degree |
| `blank_extrema.enabled`, `threshold`, `do_neg` | false, null, false | Zero samples above this S/N before the search |
| `block_sk.enabled`, `n_chan_subband`, `n_dilate`, `z_det` | false, 8192, 3, 5.0 | Add `blk_sk` and `in_bb_segment` columns (broadband RFI, used by screening); subband width in channels, dilation count, and sigma detection threshold |

## dedoppler

| Key | Default | Meaning |
|---|---|---|
| `kernel` | `jetsum` | `jetsum` searches all boxcar widths together with the smearing correction; `ddsk` searches one width at a time; `dedoppler` is sum only. `jetsum` and `ddsk` also give the drift-path spectral kurtosis (`ddsk` column) |
| `max_dd` | 10.0 | Largest drift rate searched, Hz/s |
| `min_dd` | `auto` | Smallest drift rate; `auto` means -max_dd |
| `plan` | `auto` | Spacing of the drift trials. `hybrid` doubles it with the drift rate, and is the fastest with `jetsum`; `stepped` has about half as many trials, which saves time and memory with `ddsk` and `dedoppler`; `optimal` searches every step. `auto` means `hybrid` for `jetsum` and `stepped` for the other kernels |
| `apply_smearing_corr` | true | Recover S/N lost to drift within one integration |
| `smearing_width` | `next` | Kernels `ddsk` and `dedoppler`: channels summed for the correction, drift per integration rounded down plus one (`next`) or to the nearest (`nearest`) |
| `boxcar_search.enabled`, `n_trials` | false, 10 | Boxcar trials of width 1, 2, 4, ... 2**(n_trials-1) channels; mostly superseded by the smearing correction |
| `jetsum.smearing` | `exact` | Kernel `jetsum` only: `exact` sums the channels the tone crosses in each integration; `boxcar` sums the drift per integration, rounded down |
| `jetsum.planner` | `estimate` | Kernel `jetsum` only: `measure` and `patient` time plans on the GPU first (up to 25% faster sums, but up to 13 times more GPU memory) |
| `jetsum.lorentzian.enabled`, `widths`, `width_tol` | false, [1, 3, 8, 20, 50, 120], 0.03 | Kernel `jetsum` only: Lorentzian matched-filter FWHM width trials for spectrally broadened signals (mutually exclusive with `boxcar_search`); `width_tol` picks the narrowest template within that S/N fraction of the best |

## hitsearch

| Key | Default | Meaning |
|---|---|---|
| `threshold` | 20.0 | Minimum S/N |
| `min_fdistance` | `auto` | Minimum channel spacing between hits; `auto` means `ceil(1.25 × channels spanned at max_dd)` |
| `merge_duplicates` | true | Merge hits of one signal found by several boxcars or blanking passes |
| `iterative_blanking.enabled`, `max_iter`, `padding` | true, 16, 8 | Blank found hits and search again, until nothing new is found or `max_iter` is reached |
| `comb_blanking.enabled`, `min_cluster_hits`, `drift_tol_steps`, `padding` | true, 4, 1, 3 | Detect same-drift frequency combs and dense multi-carrier RFI packs, blank all member teeth in one pass, and collapse each comb into one hit |
| `comb_blanking.max_tooth_extent`, `max_blank_frac` | 48, 0.35 | Max half-width (channels) blanked per comb tooth; max fraction of gulp pixels blanked by comb blanking |
| `comb_blanking.sk_gate`, `z_mod_gate`, `max_pack_gap_hz`, `min_pack_coherence` | 4.0, 3.0, 5000.0, 0.4 | Non-periodic dense pack gates: steady-ETI path-SK exemption, temporal-template projection, max inter-tooth gap (Hz), and min median inter-tooth time-profile correlation |

## classification

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | Post-search cross-gulp component grouping (`component_id`), Stokes-I morphology classification (`signal_class`), and carrier-catalog RFI source ID (non-destructive annotations) |
| `catalogs` | `satellites` | Bundled catalog (`satellites`, `spacecraft`, `general`), YAML/CSV path, dict, list of these, or `null` to skip RFI source matching |
| `drift_tol` | 0.05 | Base drift-rate tolerance (Hz/s) when grouping hits into one component |
| `comb_gap_mhz` | 1.0 | Max frequency gap (MHz) between adjacent comb segments stitched across gulps |
| `sparse_gap_khz` | 50.0 | Max separation (kHz) between sparse same-drift tones grouped into one component (e.g. carrier + sidebands, M-FSK) |
| `spacing_tol_hz` | 15.0 | Comb-spacing tolerance (Hz) when stitching periodic combs across gulps |

## screening

| Key | Default | Meaning |
|---|---|---|
| `enabled` | false | Apply rules to the hits |
| `rules` | null | `gbt_seticore2`, `multibeam`, a YAML path, a dict, or a list of these |
| `drop` | false | Drop failing hits instead of marking them (`screen_pass`, `screen_flags`) |
| `reject_nan` | true | Treat NaN features as failing when a limit is set |

## output

| Key | Default | Meaning |
|---|---|---|
| `rest_frame` | `barycentric` | Frame of the `f_corrected` hit column and `.dat` `Corrected_Frequency`: `barycentric`, `lsrk`, or `topocentric` (CLI `--rest-frame`) |
| `stamps.enabled` | false | Also write `<output stem>.stamps.h5` next to the main output |
| `stamps.padding`, `normalized` | 40, false | Stamp cutout settings |
| `hit_database.overwrite_obs` | true | Replace an observation already in a hit database (false raises) |

## Presets

| Preset | Changes from the defaults above |
|---|---|
| `standard` | none |
| `cadence` | `preprocess.block_sk.enabled: true`, `dedoppler.plan: optimal` |
| `gbt` | as `cadence`, plus `screening: {enabled: true, rules: gbt_seticore2, drop: false}` |
| `wideband` | `dedoppler.boxcar_search: {enabled: true, n_trials: 10}` |
