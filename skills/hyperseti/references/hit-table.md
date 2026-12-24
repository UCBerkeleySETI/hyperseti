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

## Cadence events

`find_events` and `find_et_cadence` return one row per (event, ON scan) with `event_id`,
`scan_idx`, and `filename` added to the hit columns.
