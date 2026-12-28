# hyperseti hit table columns

The source of truth is `hyperseti/io/hit_db_schema.yml` in the installed package. Tables are
sorted by descending `snr` unless `sort_hits=False`. Which optional columns appear depends
on the config (kernel, bandpass method, block SK, screening).

## Core

| Column | Units | Meaning |
|---|---|---|
| `f_start` | MHz | Frequency at the first time step |
| `f_corrected` | MHz | `f_start` in `output.rest_frame` (barycentric by default, or lsrk; equals `f_start` for topocentric or when the source position / telescope is unknown). Frame and v_corr in `hits.attrs['rest_frame']`, `['v_corr']` |
| `f_end` | MHz | Frequency at the centre of the last time step |
| `drift_rate` | Hz/s | Doppler drift rate |
| `snr` | - | Dedoppler path sum of normalized data / sqrt(N_time). Not comparable with turboSETI/seticore S/N |
| `boxcar_size` | channels | Width of the boxcar that found the hit |
| `channel_idx` | channel | Absolute channel index of `f_start` in the file |
| `gulp_channel_idx` | channel | Channel index inside its gulp |
| `driftrate_idx` | - | Index into the drift-rate axis |
| `beam_idx` | - | Beam |
| `ddsk` | - | Drift-path spectral kurtosis (kernels `ddsk` and `jetsum`) |
| `extent_lower`, `extent_upper` | channels | Signal extent around the hit |
| `signal_extent` | Hz | Width of the signal |
| `t_start`, `t_end` | MJD | Start and end of the track |
| `duration` | s | Track duration |
| `coarse_channel`, `coarse_channel_idx` | - | Coarse channel (−1 if unknown) |

## Header and pipeline bookkeeping

`telescope_id`, `machine_id`, `nfpc`, `n_integration`, `blank_count`, `n_blank`,
`gulp_idx`, `gulp_size`, `hits_in_gulp`, `bandpass`, and per beam `b{X}_gulp_mean`,
`b{X}_gulp_std`, `b{X}_gulp_flag_frac`. A `poly` bandpass adds `n_poly` and
`b{X}_gulp_poly_c{Y}`; a moving bandpass adds `bandpass_window`, `b{X}_bp_centre`, and
`b{X}_bp_spread`.

## RFI features

| Column | Meaning |
|---|---|
| `hit_sk` | Spectral kurtosis of raw data along the drift path (about 1 for noise, about 0 for a steady tone) |
| `flag_frac` | Fraction of drift-path samples on SK-flagged channels |
| `power` | Mean excess power per time sample along the drift path, in input data units |
| `blk_sk`, `in_bb_segment` | Block SK and broadband-RFI segment flag (`block_sk.enabled`) |

## Screening

| Column | Meaning |
|---|---|
| `screen_pass` | True if the hit passed every rule |
| `screen_flags` | Bit mask of failed rules; decode with `hyperseti.describe_flags(int)` |
| `mb_n_beams`, `mb_snr_contrast` | Multibeam coincidence results (`multibeam` rules) |

Flag bits: `region_reject=1, blk_sk=2, zero_drift_bb=4, hit_sk=8, zero_drift=16,
flag_frac=32, multibeam=64, beam_contrast=128`.

## Frequency-comb blanking (Stage 1)

| Column | Units | Meaning |
|---|---|---|
| `comb_n_teeth` | - | Number of comb or multi-carrier teeth collapsed into this hit (1 for single hits) |
| `comb_spacing_hz` | Hz | Fundamental frequency spacing of periodic comb (NaN if non-periodic or single hit) |
| `comb_acf_r` | - | Peak normalized log-ACF value along the comb drift row (NaN for single hits) |
| `comb_f_min`, `comb_f_max` | MHz | Minimum and maximum frequency of collapsed comb teeth (`f_start` for single hits) |
| `comb_bw_hz` | Hz | Total frequency span of collapsed comb teeth, `|comb_f_max - comb_f_min|` |
| `comb_tcorr` | - | Median inter-tooth temporal profile correlation along the comb drift path (NaN for single hits) |
| `comb_peak_cv` | - | Coefficient of variation (`std / mean`) of harvested comb tooth S/N values (NaN for single hits) |

## Component grouping and morphology classification (Stage 2)

| Column | Units | Meaning |
|---|---|---|
| `component_id` | - | Observation-wide ID grouping hits from the same physical emitter across gulps or sidebands |
| `component_n_hits`, `component_n_tones` | - | Hit table rows and total tones/teeth (`sum(comb_n_teeth)`) belonging to this component |
| `component_f_min`, `component_f_max` | MHz | Lowest and highest frequency spanned by this component |
| `component_bw_hz` | Hz | Total frequency span of this component, `|component_f_max - component_f_min|` |
| `component_spacing_hz` | Hz | Characteristic comb, subcarrier, or FSK tone spacing of this component (NaN if single tone) |
| `signal_class` | - | Physics-based Stokes-I morphology label (e.g. `CW_TONE`, `CARRIER_SIDEBANDS`, `M_FSK`, `PRN_CDMA_COMB`, `CLOCK_COMB`, `FDMA_MULTICARRIER`, `TDMA_BURST`, `WIDEBAND_CONTINUUM`) |
| `rfi_source`, `rfi_category` | - | Matched known-carrier/RFI source ID and broad category (`GNSS`, `GEO_MSS`, `LEO_MSS`, `SPACECRAFT`; empty if unmatched) |
| `rfi_source_confidence` | - | Multi-attribute match confidence for `rfi_source` in `[0, 1]` (0 when unmatched) |

## Cadence events

`find_events` and `find_et_cadence` return one row per (event, ON scan) with `event_id`,
`scan_idx`, and `filename` added to the hit columns.
