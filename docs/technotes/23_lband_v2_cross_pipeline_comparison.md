# L-band v2 cross-pipeline comparison at S/N > 12

**recall, exclusive detections, comb-aware matching, and signal classification in `hyperseti` 2.0.0**

*Note ID: TN-23 · Published: 23 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Comparing narrowband Doppler-drift search pipelines on real Green Bank Telescope (GBT) L-band observations is complicated by two effects: near the detection threshold (S/N = 10), minor differences in noise estimators create apparent misses that reflect threshold noise rather than algorithmic failure; and in heavy radio-frequency interference (RFI), `hyperseti` 2.0.0 collapses periodic satellite combs into single representative records ([TN-20](20_comb_aware_blanking.md)), which naive point-to-point cross-matchers miscount as missing hits.

This technical note extends the initial five-pipeline audit in [TN-14](14_pipeline_comparison.md) to the post-comb-blanking `lband_clean_v2` and `lband_rfi_v2` benchmark runs at ±4.0 Hz/s (across `hyperseti` 2.0.0, `turboSETI` 2.3.2, `seticore` 1.0.6, `seticore2` 1.0.6, and `bliss` commit 2026-03-20) and adds a ±10.0 Hz/s scaling comparison (`hyperseti`, `seticore2`, and `bliss`), restricting target evaluation to S/N > 12. It is written for `hyperseti` developers and search for extraterrestrial intelligence (SETI) survey analysts evaluating pipeline completeness, false-alarm behaviour, and compute cost. It has five goals:

1. Quantify `hyperseti` 2.0.0 recall against the four competing codes on both clean and RFI-rich L-band cadences at ±4.0 Hz/s and S/N > 12, separating genuine omissions from comb-collapsing artefacts.
2. Identify what `bliss` and `hyperseti` jointly detect that `seticore2` misses, and verify directly in raw HDF5 spectrograms whether `hyperseti`-only detections represent real narrowband signals (illustrating four representative cases).
3. Test scaling to ±10.0 Hz/s maximum drift rate across `hyperseti`, `seticore2`, and `bliss`.
4. Document the ten Stokes-I morphology categories (`signal_class`) and satellite source tags (`rfi_source`) produced by `hyperseti.processing.classification` across both cadences.
5. Summarize the measured advantages, limitations, and concrete follow-up actions for `hyperseti` 2.0.0.

On `lband_clean_v2` (±4.0 Hz/s), `hyperseti` misses zero bona fide narrowband signals detected by any other package and recovers 27 verified real narrowband signals missed by all four competing codes. On `lband_rfi_v2`, accounting for `hyperseti`'s comb and component spans raises coverage from 22–34% (point-only) to 99.0–99.5% across all four packages, including 99.2% (6146 of 6195) of four-pipeline consensus hits. Raising the maximum drift rate to ±10.0 Hz/s causes `bliss` to exhaust 20 GB GPU memory, more than doubles `seticore2`'s runtime (19.9 s to 43.3 s) while reducing its clean-band S/N > 12 detections by 10.0% (671 to 604), and adds only 1.4 s to `hyperseti` on clean scans (17.7 s to 19.1 s; 2.26× faster than `seticore2`) with zero hit loss and 100.0% recall on `seticore2`. Table 1 lists the related internal documents referenced in this note.

| Document | Title / role |
| :--- | :--- |
| `DESIGN_NOTES.md` | Rationale for 1D iterative blanking and drift-path `ddsk` over 2D connected components and pre-dedoppler SK masking |
| [TN-05](05_peak_finding_comparison.md) | Peak-finding comparisons motivating iterative hit blanking |
| [TN-07](07_ddsk_dedoppler_spectral_kurtosis.md) | Spectral kurtosis computed along dedoppler drift paths (`ddsk`) |
| [TN-11](11_gpu_kernels_and_blanking.md) | GPU kernel management, smearing compensation, and iterative track blanking |
| [TN-14](14_pipeline_comparison.md) | Earlier five-pipeline capability matrix and Voyager 1 / initial L-band benchmarks |
| [TN-18](18_lband_performance_optimization.md) | GBT L-band profiling and throughput optimization |
| [TN-20](20_comb_aware_blanking.md) | Stage 1 comb-aware blanking and Stage 2 component grouping and morphology classification |

*Table 1. Related `hyperseti` design documents referenced in this technical note.*

## 2. Datasets, configurations, and matching protocol

We assume that restricting reference targets to S/N > 12 while permitting candidate matches down to the shared run threshold of S/N = 10 isolates algorithmic differences from threshold-boundary noise. This choice is conservative for recall because a signal reported at S/N = 12.5 in one code and S/N = 11.2 in another is credited as a sub-threshold match rather than a miss. Results apply to GBT high-resolution filterbank observations (2.794 Hz channels, 18.254 s integrations, 16 time steps, 64 coarse channels of 1 048 576 channels each, 67 108 864 fine channels per scan) searched over ±4.0 Hz/s. They do not measure `hyperseti`'s multi-width boxcar search, which was disabled (`boxcar_search.enabled: false`) in the v2 runs.

Both datasets are six-scan ABACAD cadences targeting TIC159107668 (three ON scans: 0014, 0016, 0018) interleaved with three OFF-source stars (HIP95631, HIP94182, HIP95802; scans 0015, 0017, 0019):

- `lband_clean_v2` (compute node `blc44`, 1314.0–1501.5 MHz): a quiet L-band window containing Galactic neutral hydrogen (HI) emission near 1420.45 MHz and sparse terrestrial narrowband carriers.
- `lband_rfi_v2` (compute node `blc43`, 1501.5–1689.0 MHz): an interference-heavy band containing Inmarsat-L, GPS L1, Galileo E1, BeiDou B1I, GLONASS L1, Iridium, and GOES/Meteosat transmissions.

All five pipelines ran on the same NVIDIA GPU workstation with ±4.0 Hz/s maximum drift and S/N = 10.0 threshold. `hyperseti` 2.0.0 used `dedoppler.kernel: ddsk`, `apply_smearing_corr: true`, `plan: stepped`, `preprocess.normalize.bandpass.method: moving_median`, `preprocess.flagging.method: sk` (for normalization statistics only, not pixel masking), 32-channel edge preflagging, `gulp_size: auto` (262 144 channels), and duplicate merging. `turboSETI` (`-g y -S y`), `seticore`, `seticore2`, and `bliss` ran with their default GPU configurations.

We evaluate cross-package agreement using two matching layers on all S/N > 12 hits:

1. Point-to-point matching links hits in the same scan within 500 Hz in start frequency and 0.1 Hz/s in drift rate, reporting strict matches (S/N > 12 in both codes), relaxed matches (S/N ≥ 10 in the matched code), and frequency-only matches (500 Hz, any drift rate) to separate drift-grid disagreements.
2. Comb- and component-aware matching checks whether a reference hit without a point match falls within ±500 Hz of a `hyperseti` multi-tooth comb span (`[comb_f_min, comb_f_max]`) or grouped component span (`[component_f_min, component_f_max]`).

For every `hyperseti`-only signal on `lband_clean_v2`, we measure an independent local S/N directly from the raw HDF5 spectrogram by shifting spectra along the reported drift track, summing across the 16 integrations, and dividing the peak excess by 1.4826 × median absolute deviation (MAD) over the surrounding ±2048 channels (excluding the central ±64 channels).

## 3. Throughput, memory, and S/N calibration

Table 2 reports total hit counts, artefact indicators, wall-clock runtimes, and peak host and GPU memory across all six scans of each dataset. On `lband_clean_v2`, `hyperseti` finishes a 64-coarse-channel scan in 17.74 s median wall time (106.27 s total), outperforming `seticore2` (19.92 s), `turboSETI` (55.18 s; 3.1× slower), and `bliss` (89.31 s; 5.0× slower), and trailing only `seticore` (10.56 s). Under heavy RFI in `lband_rfi_v2`, `hyperseti`'s median scan time doubles to 36.17 s and its peak GPU memory increases from 652 MB to 3334 MB because iterative blanking runs more passes per gulp and Stage 2 groups and classifies tens of thousands of hits. Even under heavy RFI, `hyperseti` remains 1.6× faster than `turboSETI` and 3.3× faster than `bliss`, while using less than one-third of `bliss`'s 10 682 MB GPU memory. Figure 1(b) displays this runtime–memory trade-off across both datasets.

| Dataset | Pipeline | Hits (S/N ≥ 10) | Hits (S/N > 12) | Zero-drift (> 12) | At max drift (> 12) | Near DC (> 12) | Median wall (s) | Total wall (s) | Median RSS (MB) | Median GPU (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lband_clean_v2` | `hyperseti` | 909 | 789 | 367 | 0 | 0 | 17.74 | 106.27 | 1110.5 | 652.0 |
| `lband_clean_v2` | `seticore` | 188 | 163 | 68 | 1 | 6 | 10.56 | 62.97 | 437.3 | 328.0 |
| `lband_clean_v2` | `seticore2` | 776 | 671 | 338 | 0 | 0 | 19.92 | 119.15 | 456.7 | 458.0 |
| `lband_clean_v2` | `turboSETI` | 166 | 142 | 0 | 1 | 6 | 55.18 | 333.62 | 2282.1 | 518.0 |
| `lband_clean_v2` | `bliss` | 345 | 324 | 0 | 21 | 0 | 89.31 | 533.64 | 5429.9 | 10 682.0 |
| `lband_rfi_v2` | `hyperseti` | 125 038 | 73 443 | 12 022 | 3383 | 10 | 36.17 | 219.18 | 1166.8 | 3334.0 |
| `lband_rfi_v2` | `seticore` | 17 461 | 15 444 | 6455 | 139 | 9 | 10.40 | 62.12 | 437.2 | 328.0 |
| `lband_rfi_v2` | `seticore2` | 36 684 | 28 080 | 8953 | 863 | 8 | 19.86 | 119.07 | 456.6 | 458.0 |
| `lband_rfi_v2` | `turboSETI` | 17 020 | 15 015 | 0 | 20 | 9 | 58.01 | 347.97 | 2218.3 | 518.0 |
| `lband_rfi_v2` | `bliss` | 111 999 | 95 628 | 0 | 1720 | 4 | 118.61 | 721.00 | 5404.8 | 10 682.0 |

*Table 2. Per-pipeline hit counts, artefact-flag counts, median and six-scan total wall-clock runtimes, peak host resident set size (RSS), and peak GPU memory across `lband_clean_v2` and `lband_rfi_v2`. Artefact columns count S/N > 12 hits only.*

On `lband_clean_v2` consensus clusters (S/N > 12), `hyperseti`, `bliss`, and `seticore2` share a consistent local S/N scale: relative to `hyperseti`, the median S/N ratio is 0.999 for `bliss` (interquartile range, IQR, 0.976–1.009; n = 291) and 0.989 for `seticore2` (IQR 0.975–0.996; n = 667). Because `seticore` and `turboSETI` include the polyphase filterbank (PFB) bandpass shape in their coarse-channel standard deviation, their median S/N ratios relative to `hyperseti` are 0.230 (IQR 0.221–0.233; n = 152) and 0.220 (IQR 0.184–0.231; n = 131), compressing their S/N scale by ~4.4× and excluding signals with local S/N between 10 and ~44.

![lband_rfi_v2 comb-aware recall progression and per-scan runtime versus peak GPU memory](../figs/tn23_recall_and_resources.png)

*Figure 1. (a) Fraction of each reference pipeline's S/N > 12 hits in `lband_rfi_v2` accounted for by `hyperseti` 2.0.0 under point-only matching (grey), point-or-comb matching within 500 Hz and 0.1 Hz/s (blue), and point, comb, or component matching within 500 Hz (teal). (b) Median per-scan wall-clock time versus peak GPU memory (log scale) across all five pipelines on `lband_clean_v2` (filled markers) and `lband_rfi_v2` (open markers), connected by dashed lines.*

## 4. Recall and missed-hit audit

Table 3 tracks `hyperseti`'s recall on each reference pipeline's S/N > 12 hits across progressive matching criteria. On `lband_clean_v2`, `hyperseti` matches 99.4% of `seticore2` hits strictly at S/N > 12 (99.9% at S/N ≥ 10; 100.0% ignoring drift tolerance), 92.3% of `turboSETI` hits, 93.3% of `seticore` hits, and 91.4% of `bliss` hits (92.6% at S/N ≥ 10).

| Dataset | Reference pipeline | Ref. hits (S/N > 12) | Point > 12 (500 Hz, 0.1 Hz/s) | Point ≥ 10 (500 Hz, 0.1 Hz/s) | Point or comb (500 Hz, 0.1 Hz/s) | Point or comb (500 Hz, any drift) | Point, comb, or comp. (500 Hz, any drift) | Unexplained hits |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lband_clean_v2` | `turboSETI` | 142 | 92.3% | 92.3% | 92.3% | 95.1% | 96.5% | 5 |
| `lband_clean_v2` | `seticore` | 163 | 93.3% | 93.3% | 93.3% | 95.7% | 96.9% | 5 |
| `lband_clean_v2` | `seticore2` | 671 | 99.4% | 99.9% | 99.9% | 100.0% | 100.0% | 0 |
| `lband_clean_v2` | `bliss` | 324 | 91.4% | 92.6% | 92.6% | 93.5% | 93.5% | 21 |
| `lband_rfi_v2` | `turboSETI` | 15 015 | 22.6% | 27.7% | 88.7% | 95.2% | 99.5% | 70 |
| `lband_rfi_v2` | `seticore` | 15 444 | 22.7% | 28.0% | 89.0% | 95.2% | 99.5% | 71 |
| `lband_rfi_v2` | `seticore2` | 28 080 | 29.3% | 34.4% | 86.3% | 93.5% | 99.0% | 287 |
| `lband_rfi_v2` | `bliss` | 95 628 | 17.0% | 21.8% | 86.7% | 94.6% | 99.3% | 656 |

*Table 3. Fraction of each reference pipeline's S/N > 12 hits accounted for by `hyperseti` 2.0.0 across five matching stages, from strict point-to-point matching through inclusion of `hyperseti` comb spans (`[comb_f_min, comb_f_max]`) and grouped component spans (`[component_f_min, component_f_max]`).*

Clustering `lband_clean_v2` at S/N > 12 (500 Hz, 0.1 Hz/s) produces 802 per-scan clusters: 714 consensus clusters including `hyperseti`, 48 `hyperseti`-only clusters, 13 multi-pipeline clusters without `hyperseti`, and 27 single-pipeline clusters without `hyperseti`. Auditing all 40 apparent misses confirms zero bona fide narrowband omissions:

- Six multi-pipeline misses (`seticore` and `turboSETI`, S/N 46.8–49.7) are the 1500.000 MHz DC spike (one per scan), which `hyperseti`, `seticore2`, and `bliss` all excise.
- Five multi-pipeline misses (`seticore` and `turboSETI`, S/N 12.0–12.3) and 20 single-pipeline misses (`bliss`, S/N 71.2–157.3, all at ±3.83 to ±3.93 Hz/s) are Galactic HI emission at 1420.42–1420.48 MHz. Moving-median flattening in `hyperseti` and subband flattening in `seticore2` eliminate these broad astrophysical artefacts.
- Six misses (one `bliss`/`seticore2` cluster at 1484.994 MHz and five single-pipeline clusters) are detected by `hyperseti` within 5 Hz and 0.03 Hz/s at S/N 10.5–12.0.
- Three misses (one `bliss`/`seticore2` cluster at 1350.002 MHz and two `bliss` hits at 1349.995 and 1350.007 MHz) are detected by `hyperseti` within 18–50 Hz at S/N 25.1–54.9, differing only in drift rate by 0.12–0.38 Hz/s.

On `lband_rfi_v2`, naive point-to-point matching gives only 17.0–29.3% strict recall (21.8–34.4% at S/N ≥ 10), as shown in Figure 1(a). This apparent drop is an artefact of `hyperseti` 2.0.0's Stage 1 comb collapsing ([TN-20](20_comb_aware_blanking.md)): across the six scans, `hyperseti` collapses 1 011 251 periodic comb teeth into 611 comb records (up to 11 493 teeth in a single comb). As a worked example, in coarse channel 50 of scan 0014, `seticore`, `seticore2`, `turboSETI`, and `bliss` emit individual hits for the 10 kHz-spaced Inmarsat carriers at 1539.760, 1539.770, and 1539.790 MHz (raw HDF5 local S/N 3856–4610), whereas `hyperseti` emits a single `PRN_CDMA_COMB` record at 1539.770 MHz (S/N = 5266.7, `rfi_source = INMARSAT_L`) whose span `[1539.554, 1540.247]` MHz covers all 158 teeth.

Including comb spans at ±500 Hz and ±0.1 Hz/s raises recall immediately to 86.3–89.0% across all four codes; adding component spans and relaxing drift tolerance accounts for 99.0–99.5% of all S/N > 12 hits (Table 3) and 99.2% (6146 of 6195) of four-pipeline consensus hits. In the 29 sparse coarse channels of `lband_rfi_v2` (≤ 50 `seticore2` hits across all six scans), `hyperseti` achieves 100.0% frequency-match recall on all 19 three-or-more-pipeline consensus hits using point matches alone. The 49 remaining unexplained four-pipeline consensus hits in `lband_rfi_v2` all occur inside dense satellite RFI in two OFF scans (24 in coarse channel 45 near 1555.2 MHz, 24 in coarse channel 41 near 1568.5 MHz, and 1 in coarse channel 30 at 1600.994 MHz); `hyperseti` searched those gulps (returning 27–77 hits in each frequency gap) without emitting those specific peaks within 500 Hz [needs verifying: iterative-blanking 4-pass cap versus elevated local noise].

### 4.1 What `bliss` and `hyperseti` find that `seticore2` misses (±4 Hz/s)

Cross-checking hits jointly detected by `bliss` and `hyperseti` at S/N > 12 (within 500 Hz and 0.1 Hz/s) isolates signals that `seticore2` suppresses:

- On `lband_clean_v2`, `bliss` and `hyperseti` agree on 305 S/N > 12 hits, of which `seticore2` misses 48 even down to S/N ≥ 10 (52 at S/N > 12). Twenty-four of the 48 lie in a 30 kHz cluster around 1483.48–1483.51 MHz in coarse channel 6 (S/N 12–280, `ddsk` 4–83), where `seticore2` emits no hits within 5–10+ kHz owing to its broadband block-SK and subband excision. Seventeen lie 500–2500 Hz from a brighter `seticore2` hit (for example 1374.993648 MHz at S/N 61.6 sitting 1.26 kHz from an S/N 77.8 carrier, and 1500.000631 MHz at S/N 46.4 sitting 1.26 kHz from an S/N 55.5 carrier), suppressed by `seticore2`'s ~2.3 kHz top-hit window. Five have a `seticore2` hit within 500 Hz at a drift rate differing by 0.10–0.17 Hz/s.
- On `lband_rfi_v2`, `bliss` and `hyperseti` agree on 12 869 S/N > 12 hits, of which `seticore2` misses 8022 (62.3%) even down to S/N ≥ 10. Of those 8022 missed hits, 4934 (61.5%) sit 500–2500 Hz from a brighter `seticore2` hit inside its top-hit suppression window (including bright carriers up to S/N 33 059 at 1558.053 MHz), and 1153 (14.4%) have steady narrowband-like kurtosis (`ddsk ≤ 2`).

## 5. Additional narrowband detections exclusive to `hyperseti`

Of the 48 `hyperseti`-only S/N > 12 clusters in `lband_clean_v2`, 21 have a match in another pipeline at S/N 10–12, leaving 27 truly exclusive detections (11 at zero drift and 16 at non-zero drift). Direct verification in the raw HDF5 spectrograms confirms that all 27 are real narrowband signals, with independent local S/N of 10.1–89.4 (closely matching `hyperseti`'s reported S/N of 12.5–93.0) and signal exceeding 3σ in 3–16 of the 16 time integrations (median 10 of 16). Twenty-two of the 27 appear in all six ON and OFF scans, indicating persistent terrestrial narrowband carriers.

Figure 2 shows dynamic spectra and time-integrated local S/N profiles for four verified `hyperseti`-only narrowband signals from `lband_clean_v2`, illustrating why the other codes missed them:

- Panel (a), 1500.000629 MHz (scan 0016, ON, drift +0.0102 Hz/s, S/N = 93.0, local S/N = 89.4): a bright carrier sitting 629 Hz from the 1500.0 MHz DC spike and 1.26 kHz from another detected carrier, well inside the ~2.3 kHz top-hit suppression window (`±2·⌈max_drift/δ⌉`) of `seticore`, `seticore2`, and `turboSETI`, while `bliss` suppresses near-zero-drift hits.
- Panel (b), 1316.673405 MHz (scan 0017, OFF, drift −0.0102 Hz/s, S/N = 15.6, local S/N = 14.6, `ddsk = 1.44`, `CW_TONE`): a clean, low-kurtosis tone sitting 1.62 kHz from a brighter S/N = 69 carrier detected by other codes.
- Panel (c), 1374.999999 MHz (scan 0015, OFF, drift 0.0000 Hz/s, S/N = 25.0, local S/N = 24.9, `ddsk = 0.44`, `CW_TONE`): a textbook steady narrowband carrier present in all 16 integrations, sitting 536 Hz from a weaker neighbour and 1.49 kHz from a stronger carrier.
- Panel (d), 1374.996644 MHz (scan 0014, ON, drift +0.0408 Hz/s, S/N = 15.1, local S/N = 14.5, `ddsk = 2.82`): a drifting ON-scan narrowband signal lying 1.70 kHz from an S/N = 70 carrier, recovered by `hyperseti`'s iterative blanking after the brighter track is removed.

![Four verified narrowband signals in lband_clean_v2 detected exclusively by hyperseti 2.0.0](../figs/tn23_hyperseti_only_signals.png)

*Figure 2. Dynamic spectra (top of each panel, z-score normalized) and time-integrated local S/N profiles (bottom) for four verified S/N > 12 narrowband signals in `lband_clean_v2` detected exclusively by `hyperseti` 2.0.0 (no match in any other code at S/N ≥ 10). Cyan dashed lines bracket the `hyperseti` drift track; green dotted lines mark neighbouring hits detected by other pipelines within ±2.2–2.4 kHz; the red dash-dotted line marks local S/N = 12.*

Table 4 lists eight representative verified `hyperseti`-only detections from `lband_clean_v2`, including all four signals shown in Figure 2.

| Scan | Freq. (MHz) | Drift (Hz/s) | `hyperseti` S/N | Local S/N (H5) | Active integrations | `ddsk` | Nearest other hit (Hz) | ON / OFF scans |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| 0016 (ON) | 1500.000629 | +0.0102 | 93.0 | 89.4 | 16 / 16 | 6.66 | 628.6 | 3 / 3 |
| 0017 (OFF) | 1483.489442 | +0.0612 | 79.6 | 77.1 | 15 / 16 | 30.35 | 75.4 | 3 / 3 |
| 0014 (ON) | 1441.946763 | +0.0000 | 28.4 | 28.5 | 15 / 16 | 3.49 | 500.4 | 3 / 2 |
| 0015 (OFF) | 1374.999999 | +0.0000 | 25.0 | 24.9 | 16 / 16 | 0.44 | 536.4 | 3 / 3 |
| 0017 (OFF) | 1483.502367 | +0.0000 | 19.1 | 18.2 | 8 / 16 | 11.26 | 4445.2 | 3 / 3 |
| 0017 (OFF) | 1316.673405 | −0.0102 | 15.6 | 14.6 | 13 / 16 | 1.44 | 1617.5 | 3 / 3 |
| 0014 (ON) | 1399.995435 | +0.0000 | 15.1 | 14.7 | 11 / 16 | 2.14 | 586.7 | 3 / 3 |
| 0014 (ON) | 1374.996644 | +0.0408 | 15.1 | 14.5 | 11 / 16 | 2.82 | 1701.5 | 1 / 0 |

*Table 4. Representative verified `hyperseti`-only S/N > 12 detections in `lband_clean_v2` with no match in any other pipeline at S/N ≥ 10 (within 500 Hz and 0.1 Hz/s). Independent local S/N and active time integrations (> 3σ per integration) are measured directly from the raw HDF5 spectrograms.*

On `lband_rfi_v2`, 50 231 of `hyperseti`'s 73 443 S/N > 12 hits have no point match in another pipeline at S/N ≥ 10 within 500 Hz and 0.1 Hz/s (42 259 remain unmatched ignoring drift). These additional hits are overwhelmingly dense RFI structure exposed by iterative blanking: 77.1% (38 720) are `FDMA_MULTICARRIER`, 7.4% (3723) are `TDMA_BURST`, and 5.0% (2501) are `IMPULSIVE_NARROWBAND`, while 79.2% (39 774) have `ddsk > 2`. Restricting the 42 259 frequency-unmatched hits to steady narrowband-like tracks (`ddsk ≤ 2`) leaves 9250 hits (21.9%), of which 9093 belong to `FDMA_MULTICARRIER` packs and only 65 are isolated `CW_TONE` hits.

## 6. Scaling to ±10 Hz/s maximum drift (`hyperseti`, `seticore2`, `bliss`)

To test wider drift-rate searches without the ~4.4× S/N compression of `turboSETI` and `seticore` v1, we re-ran both six-scan L-band cadences at ±10.0 Hz/s maximum drift (S/N threshold 10, evaluated at S/N > 12) for `hyperseti` 2.0.0, `seticore2` 1.0.6, and `bliss`.

`bliss` cannot complete a ±10.0 Hz/s search on the 20 GB RTX A4500 workstation: on scan 0014 of `lband_clean`, `bliss_find_hits` aborted after 4.5 s and 16 226 MB of GPU allocation (`find_components_above_threshold_cuda did not have enough vRAM to continue`). Because `bliss`'s 2D connected-components kernel materializes the full `(drift, frequency)` plane for a 1 048 576-channel coarse channel in device memory, increasing the drift range by 2.5× pushes its footprint past 20 GB.

Table 5 compares `hyperseti` and `seticore2` at ±10.0 Hz/s against their ±4.0 Hz/s baselines. Under `hyperseti`'s stepped drift plan, raising `max_dd` from ±4.0 to ±10.0 Hz/s adds only 1.40 s (+8%) on clean L-band scans (17.74 s to 19.14 s) and 6.71 s (+19%) on heavy-RFI scans (36.17 s to 42.88 s), with clean-band GPU memory rising modestly from 652 MB to 740 MB. In contrast, `seticore2`'s Taylor-tree drift blocks scale linearly with maximum drift, more than doubling its wall time on both clean (19.92 s to 43.34 s; +118%) and RFI-rich scans (19.86 s to 43.67 s; +120%). At ±10.0 Hz/s, `hyperseti` is 2.26× faster than `seticore2` on clean L-band and slightly faster in median scan time on heavy RFI (beating `seticore2` on four of the six RFI scans).

| Dataset (±10 Hz/s) | Pipeline | Hits (S/N ≥ 10) | Hits (S/N > 12) | Δ Hits > 12 vs ±4 Hz/s | Median wall (s) | Δ Wall vs ±4 Hz/s | Total wall (s) | Median GPU (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lband_clean_v2_dd10` | `hyperseti` | 909 | 789 | 0 (0.0%) | 19.14 | +1.40 s (+8%) | 118.18 | 740.0 |
| `lband_clean_v2_dd10` | `seticore2` | 690 | 604 | −67 (−10.0%) | 43.34 | +23.42 s (+118%) | 260.23 | 458.0 |
| `lband_clean_v2_dd10` | `bliss` | — | — | OOM (`rc=134`) | — | — | — | > 16 226 |
| `lband_rfi_v2_dd10` | `hyperseti` | 86 578 | 53 751 | −19 692 (−26.8%) | 42.88 | +6.71 s (+19%) | 272.18 | 2633.0 |
| `lband_rfi_v2_dd10` | `seticore2` | 20 710 | 17 406 | −10 674 (−38.0%) | 43.67 | +23.81 s (+120%) | 261.94 | 458.0 |

*Table 5. Hit counts, deltas relative to ±4.0 Hz/s, median and six-scan total wall-clock times, and peak GPU memory at ±10.0 Hz/s maximum drift rate (`bliss` aborted with a CUDA out-of-memory error on scan 0014).*

Wider drift limits also widen `seticore2`'s single-hit suppression window from ~2.3 kHz to ~5.8 kHz, directly reducing its completeness:

- On `lband_clean_v2_dd10`, `hyperseti` retains all 789 S/N > 12 hits identically to ±4.0 Hz/s and achieves 100.0% recall on `seticore2` (604 of 604 at S/N ≥ 10; 99.5% / 601 strict at S/N > 12). Meanwhile, `seticore2` loses 67 real S/N > 12 hits (−10.0%), and its recall on `hyperseti` drops from 90.2% at ±4.0 Hz/s to 80.5% (635 of 789 at S/N ≥ 10; 78.6% strict). Of the 154 `hyperseti` hits missed by `seticore2`, 118 lie 0.5–6.0 kHz from a brighter `seticore2` hit inside its expanded top-hit window, and 36 lie in coarse channel 6 (1483.48–1483.51 MHz). S/N calibration remains tightly matched (`seticore2 / hyperseti` median 0.990, IQR 0.977–0.997, n = 620).
- On `lband_rfi_v2_dd10`, `seticore2` loses 38.0% of its S/N > 12 hits (28 080 to 17 406), whereas `hyperseti` collapses 1 126 505 comb teeth into 615 comb records (up to 12 569 teeth per comb) and accounts for 99.0% (17 230 of 17 406) of `seticore2`'s S/N > 12 hits once comb and component spans are included (35.6% point-only, 84.0% with comb spans at ±500 Hz and ±0.1 Hz/s, and 92.0% ignoring drift).

## 7. Signal classification categories and RFI source tagging

Stage 2 (`hyperseti/processing/classification/classify.py`) groups stitched hits into physical emitter components (`component_id`), assigns one of ten physics-based Stokes-I morphology labels (`signal_class`), and matches components against multi-attribute known-carrier catalogues (`rfi_source`) using frequency overlap, morphology, spacing, drift regime, and path SK. Table 6 details the decision criteria and measured S/N > 12 statistics (±4.0 Hz/s) for every `signal_class` across `lband_clean_v2` and `lband_rfi_v2`.

| `signal_class` | Physical decision rule (`classify.py`) | Clean hits (> 12) | RFI hits (> 12) | RFI teeth represented | RFI med. S/N | RFI med. `ddsk` | RFI med. extent (Hz) | Top `rfi_source` tags (`lband_rfi_v2`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `CW_TONE` | Single-hit component; `hit_sk < 15` and spectral extent below continuum threshold `max(500 Hz, 10 × smear)` | 309 | 1474 | 1474 | 14.0 | 7.44 | 114.6 | None (untagged) |
| `IMPULSIVE_NARROWBAND` | Single-hit component; `hit_sk ≥ 15` and spectral extent below broadband threshold `max(200 Hz, 6 × smear)` | 72 | 2610 | 2610 | 16.1 | 45.48 | 114.6 | None (untagged) |
| `CARRIER_SIDEBANDS` | 2–5 hits; central carrier ≥ 2× brighter than strongest sideband with ≥ 1 symmetric ±Δf pair | 30 | 108 | 108 | 25.1 | 25.21 | 110.4 | None (untagged) |
| `M_FSK` | 2–8 equal-power tones (top < 2× second, S/N CV ≤ 0.35), uniform spacing for M ≥ 3, narrow extent, `hit_sk < 15` | 64 | 549 | 549 | 14.7 | 7.28 | 44.7 | None (untagged) |
| `PRN_CDMA_COMB` | Collapsed comb or ≥ 6 tones; periodic (`ACF ≥ 0.12`), not low-CV clock comb, not zero-drift narrow bursty raster | 0 | 243 | 336 417 | 56.1 | 10.65 | 67.1 | `GALILEO_E1_OS`, `INMARSAT_L`, `GPS_L1_CA` |
| `CLOCK_COMB` | Collapsed comb or ≥ 6 tones; periodic (`ACF ≥ 0.12`) with uniform tooth power (`CV < 0.35`) and low SK (`< 5.0`) | 0 | 95 | 42 281 | 17.7 | 2.20 | 41.9 | None (untagged) |
| `FDMA_MULTICARRIER` | Non-periodic ≥ 6-tone pack, zero-drift narrow bursty periodic raster (`abs(drift) < 0.05 Hz/s`, extent < 50 Hz, SK ≥ 10), or ≥ 4 sparse hits | 203 | 60 744 | 691 607 | 16.7 | 4.84 | 11.2 | `INMARSAT_L`, `BEIDOU_B1I`, `GOES_METEOSAT_L` |
| `TDMA_BURST` | Single or multi-hit component with `hit_sk ≥ 15` and broadband extent `≥ max(200 Hz, 6 × smear)` | 0 | 3811 | 3811 | 18.5 | 50.30 | 421.9 | `IRIDIUM` |
| `WIDEBAND_CONTINUUM` | Single-hit component; `hit_sk < 15` and spectral extent `≥ max(500 Hz, 10 × smear)` | 0 | 166 | 166 | 15.4 | 8.17 | 926.2 | None (untagged) |
| `UNKNOWN` | Sparse 2–3 hit component not matching `CARRIER_SIDEBANDS`, `M_FSK`, or `TDMA_BURST` | 111 | 3643 | 3643 | 16.5 | 41.48 | 139.7 | None (untagged) |

*Table 6. Decision criteria from `hyperseti/processing/classification/classify.py` and measured S/N > 12 statistics (±4.0 Hz/s) for all ten `signal_class` categories across `lband_clean_v2` (789 hits) and `lband_rfi_v2` (73 443 hits). 'RFI teeth represented' sums `comb_n_teeth` across S/N > 12 rows; `smear` denotes intra-integration Doppler smearing `abs(drift) × Δt`.*

Two operational properties stand out in Table 6. First, on `lband_clean_v2`, Stage 2 produces zero false satellite identifications (`rfi_source` is empty for all 789 hits) and zero false `PRN_CDMA_COMB`, `CLOCK_COMB`, `TDMA_BURST`, or `WIDEBAND_CONTINUUM` labels. Second, on `lband_rfi_v2`, 36.0% (26 434 of 73 443) of S/N > 12 hits receive a high-confidence satellite constellation tag (`INMARSAT_L`: 19 804; `IRIDIUM`: 3643; `BEIDOU_B1I`: 1694; `GOES_METEOSAT_L`: 1196; `GALILEO_E1_OS`: 42; `GPS_L1_CA`: 33; `GLONASS_L1_OF`: 22), while steady isolated narrowband signals (`CW_TONE`, 1474 hits) are never falsely tagged as satellite constellations even when they lie inside satellite frequency allocations.

## 8. Advantages, limitations, and recommendations

The v2 L-band benchmarks confirm four practical advantages of `hyperseti` 2.0.0:

- Completeness near strong interference and at high drift rates: iterative 1D track blanking recovers weaker narrowband signals 0.5–6.0 kHz from bright carriers or DC spikes without the island merging of 2D connected components (`bliss`) or the drift-dependent top-hit suppression window of `seticore`, `seticore2`, and `turboSETI` (`DESIGN_NOTES.md`). Raising `max_dd` to ±10.0 Hz/s costs `hyperseti` zero clean-band hits while costing `seticore2` 10.0% of its clean-band hits.
- Bandpass-flat local S/N: moving-median flattening eliminates PFB-edge false positives and Galactic HI artefacts (25 false HI hits across `bliss`, `seticore`, and `turboSETI` on `lband_clean_v2`) while staying within 1% of `bliss` and `seticore2` S/N calibration and ~4.4× more sensitive than `seticore` and `turboSETI`.
- Built-in RFI diagnostics and comb compression: drift-path `ddsk`, Stage 1 comb collapsing (compressing > 10⁶ comb teeth into ~611–615 records), and Stage 2 morphology and constellation tagging provide immediate downstream filtering handles without pre-dedoppler SK pixel masking.
- Superior high-drift scaling and bounded GPU memory: at ±10.0 Hz/s, `hyperseti` is 2.26× faster than `seticore2` on clean scans (19.1 s vs 43.3 s) and slightly faster in median scan time on heavy RFI (42.9 s vs 43.7 s), while using 0.74–2.63 GB GPU memory where `bliss` overflows a 20 GB RTX A4500.

Four limitations remain:

- RFI-dependent runtime and GPU memory scaling: whereas `seticore2` holds constant runtime and memory (458 MB GPU) between clean and RFI bands at a given drift limit, `hyperseti`'s wall time roughly doubles and its peak GPU memory grows 3.6–5.1× (652–740 MB to 2633–3334 MB) in `lband_rfi_v2`.
- High uncollapsed FDMA/burst hit volume: `hyperseti` still emits 73 443 S/N > 12 hits on `lband_rfi_v2` at ±4.0 Hz/s (53 751 at ±10.0 Hz/s), dominated by `FDMA_MULTICARRIER` rows, requiring downstream `ddsk` or `signal_class` screening in satellite bands.
- Interval-aware cross-matching requirement: standard point-to-point cross-matchers under-report `hyperseti`'s RFI-band recall by ~50–60 percentage points unless updated to match `[comb_f_min, comb_f_max]` and `[component_f_min, component_f_max]` spans.
- Hardware and feature scope: `hyperseti` requires an NVIDIA GPU (no CPU fallback) and does not perform GUPPI raw-voltage beamforming; multi-width `boxcar_search` was disabled in these v2 runs and its L-band throughput overhead remains unmeasured.

To act on these findings, implementation requires three steps:

1. Ensure external cross-pipeline benchmarking scripts treat `[comb_f_min, comb_f_max]` and `[component_f_min, component_f_max]` as matched intervals when evaluating `hyperseti` 2.0.0 against point-hit pipelines.
2. Benchmark a post-search filter on `lband_rfi_v2` combining `ddsk ≤ 2` and `rfi_source == ''` to quantify RFI hit reduction against synthetic drifting technosignature recall.
3. Measure throughput and false-alarm rates on `lband_clean_v2` with `boxcar_search.enabled: true` so survey configurations can trade width sensitivity against runtime on full 64-coarse-channel nodes.

## Code and data availability

Classifier definitions and bundled known-carrier catalogues are part of this repository in `hyperseti/processing/classification/classify.py` and `hyperseti/processing/classification/catalogs/satellites.yaml`. The external multi-pipeline benchmarking harness and the raw GBT Breakthrough Listen L-band HDF5 cadences (`blc44` and `blc43`, targeting TIC159107668) are not part of the `hyperseti` repository and are not distributed with it.

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on the `lband_clean_v2` and `lband_rfi_v2` benchmark outputs, direct HDF5 spectrogram verification, `DESIGN_NOTES.md`, and `hyperseti/processing/classification/classify.py`.
