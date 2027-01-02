# Hitsearch

With the `ddsk` and `dedoppler` kernels, the dedoppler step turns each gulp into an array of S/N values,
one for every drift-rate trial, beam, and frequency channel. With the default `jetsum` (ESAM) kernel, the
dedoppler step instead reduces each channel directly to its best drift rate and width without storing the
full dedoppler plane. Hitsearch finds the local maxima above a threshold, records each one as a 'hit', and
measures its properties. This page explains how peaks are found, how the pipeline combines repeated
searches and comb blanking, and what each column of the hit table means.

## Doppler 'butterflies'

A narrowband signal does not appear as a single bright pixel in dedoppler space. Instead, it produces a
'butterfly' pattern (or 'footprint'), which narrows to a 'waist' at the drift-rate trial that matches the
signal. At the waist, the signal power is concentrated in the fewest channels; away from it, the power
spreads over more channels and forms the butterfly 'wings'. For high drift rates, one hit's footprint can
cover a large fraction of the search space, so the peak finder must avoid reporting the wings as separate hits.

![butterfly](https://user-images.githubusercontent.com/713251/230712277-7aed5bc5-cff3-4684-b220-5f9a7b018f82.png)

## Finding peaks

Hyperseti finds peaks on the GPU in three stages, separately for each beam:

1. For every frequency channel, take the maximum over all drift-rate trials.
2. Split the channels into blocks of `K` channels, where `K` is the largest power of two not greater than `min_fdistance`, and keep the maximum of each block if it exceeds `threshold`.
3. Group the remaining peaks that lie less than `min_fdistance` channels apart, and keep the brightest peak in each group.

The two hitsearch settings are:

```python
config['hitsearch'] = {
    'threshold': 20,           # S/N above which a peak is a hit
    'min_fdistance': 'auto',   # minimum channel spacing between hits ('auto': computed)
}
```

The dedoppler kernel divides each sum by √N_time, so `threshold` is in the same S/N units as the
normalized data. When `min_fdistance` is `'auto'` (or `None`), the pipeline sets it to
`ceil(1.25 × |(N_time - 1) × t × max_dd / Δf|)`, that is 1.25× the number of channels that a signal at the
maximum drift rate crosses between the first and last samples, for `N_time` samples of length `t` and
channel width `Δf`. The 25% margin keeps the outer butterfly wings of a bright signal inside the exclusion
zone. For example, the Voyager file has 16 samples of 18.25 s and 2.79 Hz channels, so a 10 Hz/s search
gives `min_fdistance = 1225` and `K = 1024`.

The minimum spacing is what separates one hit from its own butterfly wings, but it also hides any weaker,
genuine hit within `min_fdistance` channels of a brighter one. [Iterative blanking](#iterative-blanking)
recovers those hits.

## Boxcar trials and merging

A signal that is wider than one channel has a lower S/N in any single channel. Boxcar trials recover that
S/N by summing adjacent channels. With `config['dedoppler']['boxcar_search'] = {'enabled': True,
'n_trials': N}`, the pipeline runs the dedoppler once per gulp, then filters the dedoppler plane and runs
hitsearch for boxcar widths of 1, 2, 4, ..., 2^(N-1) channels, so extra widths cost a filter pass each
rather than a dedoppler. The filtered sums are scaled so the noise level, and therefore the threshold, stays
the same. The [jetsum kernel](dedoppler.md#jetsum-kernel) searches all the widths together instead, which is
faster when there are many of them.

The boxcar search is off by default, and the `wideband` preset turns it on with 10 trials. It is now mostly
superseded by the [smearing correction](dedoppler.md#boxcar-trials-and-the-smearing-correction), which
recovers the S/N that a drifting signal loses within one integration, the main reason boxcar trials were
run. Boxcar trials still help with signals that are intrinsically wider than a channel, but may be removed
in a later version.

The same signal is often found in several boxcar trials. With `hitsearch.merge_duplicates: true` (the default),
the pipeline merges them: it takes hits in order of decreasing S/N and drops any other hit in the same beam
whose drift-rate index and channel index are both within `w + 1` of it, where `w` is the larger of the two
boxcar widths. Each hit records the width that found it as `boxcar_size`.

Boxcar trials combine with the [smearing correction](dedoppler.md#boxcar-trials-and-the-smearing-correction)
(on by default): each trial applies the convolution of the width boxcar and the drift row's smearing boxcar,
normalized so that S/N stays calibrated.

## Signal extent

The width of the butterfly waist reflects the signal's own bandwidth. For each hit, `utils.extent.get_signal_extent`
starts at the peak and steps along the channels at the hit's drift rate, in both directions, until the S/N
falls below half the detection threshold (with a floor of S/N 5), searching at most 512 channels each way.
The hit records the result in three columns:

* `extent_lower` is the offset in channels to the lower edge (zero or negative).
* `extent_upper` is the offset in channels to the upper edge.
* `signal_extent` is the total width in Hz, `(|extent_lower| + |extent_upper|) × Δf`.

## Iterative blanking

The minimum spacing between peaks means that a bright hit can hide weaker ones nearby. 'Iterative blanking'
finds them: after each search, the pipeline zeroes every new hit along its drift path in the input
frequency-time data, where signals have much smaller footprints than in dedoppler space, and then searches
again. In the example below, blanking the brightest hit reveals the weaker hits that it was hiding.

![Iterative-blanking](https://user-images.githubusercontent.com/713251/227689177-42e81c48-53cc-4eb9-a8f9-4cea8ce37f2e.png)

Iterative blanking is on by default in `DEFAULT_CONFIG` (`hitsearch.iterative_blanking: {enabled: true, max_iter: 16, padding: 8}`), where `max_iter` is the
maximum number of search iterations and `padding` is the number of extra channels blanked either side of each hit's drift path,
beyond the hit's [signal extent](#signal-extent). Set `iterative_blanking: {enabled: false}` (or `iterative_blanking: false`) to turn it off.
Blanking stops early if an iteration finds no new hits, and each hit records the iteration that found it as `blank_count`.
Most gulps need only a few iterations. In crowded ones `max_iter` may be reached while hits are still being found, and weaker
signals there may be missing: hyperseti then logs a warning with the number of gulps.

## Comb-aware blanking and classification

Periodic frequency combs (such as clock harmonics) and dense multi-carrier RFI packs can produce hundreds of
same-drift hits in one gulp, saturating iterative blanking. With `hitsearch.comb_blanking` enabled (the
default), hyperseti checks each iteration's hits for same-drift clusters of at least `min_cluster_hits`
(default 4), detects periodic combs via the log-autocorrelation along the drift row and coherent non-periodic
packs via inter-tooth spacing (`max_pack_gap_hz`, 5 kHz) and temporal coherence (`min_pack_coherence`, 0.4),
with steady-signal exemption gates (`sk_gate`, `z_mod_gate`) so clean narrowband tones are not swept into a
pack. All harvested teeth are blanked in one pass and collapsed into one representative hit carrying the
`comb_*` summary columns.

After all gulps finish, `classification` (also on by default) adds non-destructive annotations across the
whole observation: `classify_hits` groups hits from one emitter across gulp boundaries into `component_id`,
assigns a Stokes-I morphology label (`signal_class`), and matches against known-carrier catalogues
(`rfi_source`, `rfi_category`, `rfi_source_confidence`). See [TN-20](../technotes/20_comb_aware_blanking.md)
for details.

```mermaid
flowchart TD
    prep(["<b>Preprocessed gulp</b><br/>(T, B, F) in S/N units"])
    flag_chk{"flagged_fraction<br/>> max_flag_frac?"}
    skip["<b>Skip gulp / beam(s)</b><br/>bypass dedoppler & hitsearch"]

    subgraph iter_loop ["Iterative blanking loop (blank_count = 1 .. max_iter)"]
        direction TB
        dd["<b>Dedoppler</b><br/>run once on current gulp"]
        box["<b>Boxcar & 3-stage GPU peak finder</b><br/>for each width B: filter/smear_corr → max over drift →<br/>block-K max → min_fdistance NMS"]
        merge["<b>Merge duplicates</b><br/>merge_hits across boxcar widths"]
        comb{"comb_blanking<br/>enabled?"}
        harvest["<b>Comb-aware harvesting</b><br/>log-ACF lattice detection + steady-ETI exemption gates"]
        stop_chk{"New hits found and<br/>blank_count < max_iter?"}
        blank["<b>Blank hit drift tracks</b><br/>measure signal_extent & zero tracks (+ padding) in gulp"]

        dd --> box --> merge --> comb
        comb -->|"Yes"| harvest --> stop_chk
        comb -->|"No"| stop_chk
        stop_chk -->|"Yes"| blank --> dd
    end

    own["<b>Gulp ownership & concat</b><br/>keep hits whose drift midpoint lies inside gulp"]
    post["<b>Post-processing</b> <i>(optional)</i><br/>classify_hits · screen_hits · add_rest_frame (f_corrected)"]
    out(["<b>HitBrowser & outputs</b><br/>.hitdb (Parquet) · .csv · .dat · .hits · .stamps.h5"])

    prep --> flag_chk
    flag_chk -->|"Yes"| skip
    flag_chk -->|"No"| dd
    stop_chk -->|"No"| own --> post --> out

    classDef io fill:#f5ebe0,stroke:#834b26,stroke-width:1.5px,color:#332e31
    classDef stage fill:#fdf6ec,stroke:#a55a27,stroke-width:1.5px,color:#332e31
    classDef opt fill:#fffaf5,stroke:#a3948f,stroke-width:1.5px,stroke-dasharray:5 3,color:#332e31
    classDef decision fill:#fef3dc,stroke:#c27829,stroke-width:1.5px,color:#332e31
    classDef veto fill:#fdecea,stroke:#b84233,stroke-width:1.5px,color:#6e1f16

    class prep,out io
    class dd,box,merge,harvest,blank,own stage
    class post opt
    class flag_chk,comb,stop_chk decision
    class skip veto
```

## Hit table columns

`find_et` returns every hit in one Pandas DataFrame, sorted by decreasing S/N. The columns fall into the
groups below; the [hit database schema](../usage/hit_db.ipynb#database-schema) gives the data type and units of each.

| Group | Columns |
|---|---|
| Detection | `drift_rate` (Hz/s), `f_start` (MHz), `f_corrected` (MHz, `f_start` in `output.rest_frame`), `snr`, and `ddsk` when `kernel` is `'ddsk'` or `'jetsum'` |
| Position | `channel_idx` (in the file), `gulp_channel_idx` (in the gulp), `beam_idx`, `driftrate_idx` |
| Extent | `extent_lower`, `extent_upper`, `signal_extent`, `t_start`, `t_end` (MJD), `duration` (s), `f_end` (MHz), `coarse_channel`, `coarse_channel_idx` |
| Interference features | `power`, `hit_sk`, `flag_frac`, and `blk_sk` and `in_bb_segment` when `blk_sk` is enabled |
| Pipeline | `boxcar_size`, `blank_count`, `n_blank`, `gulp_idx`, `gulp_size`, `hits_in_gulp` |
| Comb blanking | `comb_n_teeth`, `comb_spacing_hz`, `comb_acf_r`, `comb_f_min`, `comb_f_max`, `comb_bw_hz`, `comb_tcorr`, `comb_peak_cv` |
| Classification | `component_id`, `component_n_hits`, `component_n_tones`, `component_f_min`, `component_f_max`, `component_bw_hz`, `component_spacing_hz`, `signal_class`, `rfi_source`, `rfi_category`, `rfi_source_confidence` |
| Normalization | `bandpass`, `bandpass_window`, `bX_bp_centre`, `bX_bp_spread`, `bX_gulp_mean`, `bX_gulp_std`, `bX_gulp_flag_frac` for each beam `X`, and `n_poly` and `bX_gulp_poly_cY` for a polynomial bandpass |
| Screening | `screen_pass`, `screen_flags`, and (with a `multibeam` section) `mb_n_beams` and `mb_snr_contrast` |
| File | numeric header values, such as `n_integration`, `telescope_id`, `machine_id` and `nfpc` |

The coarse-channel columns are -1 when hyperseti cannot determine the number of fine channels per coarse
channel; the section on [DC spike removal](preprocessing.md#dc-spike-removal) explains how it finds that number.

`f_corrected` is `f_start` referred to the rest frame in `output.rest_frame`: `barycentric` (the default,
the solar system barycentre), `lsrk` (the kinematic local standard of rest, in which the barycentre moves at
20 km/s towards RA 18h, Dec +30° (B1900), as defined by astropy's `LSRK` frame) or `topocentric` (the
telescope, so `f_corrected` equals `f_start`). The LSRK frequency applies the barycentric Doppler factor and
then the LSRK one, `f_lsrk = f_topo / ((1 + v_bary/c)(1 + v_off/c))`, where `v_off` is the LSRK radial
velocity of an object at rest at the barycentre (±20 km/s at most).

Hyperseti computes one correction for the observation midpoint, `f_corrected = f_start / (1 + v_corr / c)`, and does not correct
drift rates. The frame actually applied and `v_corr` (m/s) are in the table's
`attrs['rest_frame']` and `attrs['v_corr']`, and are stored with the observation in a hit database. The
barycentric correction needs the source position and a known telescope; without them, as for most
simulated data, `f_corrected` equals `f_start` and `attrs['rest_frame']` is `topocentric`. The
`Corrected_Frequency` column of `.dat` files is the same value, and `tsdat`, `hsconvert` and `findET` take
`--rest-frame barycentric|lsrk|topocentric` (`--no-barycentric` still works and means `topocentric`).

The interference features describe each hit's drift path in the raw data:

* `power` is the mean excess power per time sample, in the input data units.
* `hit_sk` is the spectral kurtosis along the drift path, which is about 1 for noise, about 0 for a steady tone, and much larger than 1 for bursty interference.
  It is measured in one channel per time sample, the hit's own channel, however wide the boxcar that found the hit, and
  the `ddsk` column is the same quantity. A burst that is spread over many channels has little power in any one of them, so its
  `hit_sk` is lower than that of a narrow burst: in a test with simulated signals of S/N 150 that were on for 4 of 16 time samples, the
  median was about 160 for one-channel signals but 7 for signals 64 channels wide. A `hit_sk_limit` chosen for narrow
  signals can therefore pass wide bursts.
* `flag_frac` is the fraction of the path that lies on channels flagged by [SK flagging](preprocessing.md#spectral-kurtosis-flagging).
* `blk_sk` and `in_bb_segment` give the block SK of the hit's subband, and whether that subband is flagged as [broadband interference](preprocessing.md#block-spectral-kurtosis-and-broadband-interference).

To plot and inspect individual hits, use the [`HitBrowser`](../usage/hit_browser.ipynb) that `find_et` returns.
