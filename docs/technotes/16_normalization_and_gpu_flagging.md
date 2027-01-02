# Normalization and GPU RFI flagging

**mask-aware bandpass normalization, GPU RFI flagging, and preflagging**

*Note ID: TN-16 · Published: 21 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Earlier spectral kurtosis (SK) notes ([TN-04](04_sk_flag.md), [TN-07](07_ddsk_dedoppler_spectral_kurtosis.md), and [TN-09](09_sk_flagging_revisited.ipynb)) established per-channel SK flagging and dedoppler-path SK (`ddsk`). During the `hyperseti` 2.0.0 overhaul, preprocessing was expanded with mask-aware moving-median normalization, exact raw-power recovery for SK diagnostics, two new GPU flagging algorithms (IQRM and SumThreshold), known-bad frequency preflagging, adaptive DC-spike leakage blanking, and gulp-level `max_flag_frac` skipping. This note records those design choices and their measured behaviour on Voyager 1 for pipeline developers and observers.

## 2. Why flagged channels are excluded from statistics, not dedoppler

A central architectural constraint (`DESIGN_NOTES.md`) separates `hyperseti` from pipelines that zero SK-flagged channels before dedoppler. A genuine drifting narrowband tone enters and leaves each fine channel briefly, producing high per-channel time-series kurtosis; the Voyager 1 carrier itself registers `flag_frac = 1.0` under default SK thresholds. Zeroing SK-flagged channels before dedoppler would excise real drifting technosignatures.

`hyperseti` therefore uses per-channel flags (`preprocess.flagging`) strictly to exclude contaminated channels from normalization statistics, while keeping those channels in the dedoppler input and recording each hit's flagged fraction as `flag_frac`. Entire gulps (or beams) are skipped only when the flagged fraction exceeds `preprocess.flagging.max_flag_frac` (default 0.6). Screening bursty interference relies instead on dedoppler-path kurtosis (`ddsk` and `hit_sk`), which stays near or below 1 along a steady drifting track.

## 3. Mask-aware normalization and exact raw-power SK recovery

The default bandpass model in `hyperseti` 2.0.0 changed from a moving average to a mask-aware moving median (`preprocess.normalize.bandpass.method: moving_median`) paired with median absolute deviation (MAD) noise estimation. Because strong narrowband RFI biases moving-average baselines and standard deviations, the median/MAD combination stabilizes S/N calibration across crowded bands without losing sensitivity on clean bands.

Previously, `hit_sk` and `blk_sk` reconstructed raw power from normalized spectra using only a single gulp-wide offset, introducing a ~3% error in `hit_sk` when a moving bandpass removed per-integration baseline shifts. `normalize()` now stores the per-integration baseline as `preprocess['time_offset']`, so exact raw power is recovered via `raw = (normalized + time_offset[t]) × scale + level`. In regression tests (`test_hit_sk_uses_exact_raw_power`), `hit_sk` agrees with direct raw-sample SK to $4 \times 10^{-8}$.

## 4. GPU flagging methods, preflag bands, and adaptive DC-spike blanking

Two GPU flagging algorithms now join `sk` in `hyperseti.processing.preprocess.flagging` and can be combined as a list:

- `iqrm` (Morello et al. 2022): a locally adaptive interquartile-range outlier test on per-channel $\log_2(\text{SK})$ (both tails) or coefficient of variation (`cv`), vectorized in CuPy to process $10^6$ channels in one pass and verified bit-identical to the reference implementation.
- `sumthreshold` (Offringa et al. 2010): flags runs of elevated `(time, channel)` residuals above a moving-median bandpass via one CUDA kernel per window size (`hyperseti/kernels/sumthreshold.py`), promoting channels exceeding `max_frac_chan` to the channel mask.

| Flagging method (Voyager 1, 1 048 576 channels) | Channels flagged | GPU time (ms) | Carrier S/N change |
| :--- | :---: | :---: | :---: |
| `sk` (default) | 39 | 3 | Baseline |
| `iqrm` (`statistic: sk`) | 2.1% | 190 | $< 1\%$ |
| `iqrm` (`statistic: cv`) | 1.1% | 95 | $< 1\%$ |
| `sumthreshold` (`axes: frequency`) | 309 | 93 | $< 1\%$ |

*Table 1. GPU flagging benchmarks on the Voyager 1 test file (`design/hyperseti_2.0.0_pr.md`). IQRM's 1–2% flagged fraction reflects its expected ~0.7% false-flag rate on pure Gaussian noise at threshold 3.*

Two additional preprocessing guards clean persistent instrumental and terrestrial artefacts before normalization:

1. Known-bad preflagging (`preprocess.preflag`): accepts inline frequency intervals or YAML/CSV flag files (including the bundled `gbt_known_rfi` list matching `seticore2`'s four rejected GBT bands), excluding overlapping channels from statistics and zeroing them like coarse-channel edges.
2. Adaptive DC-spike leakage blanking (`preprocess.dc_spike.n_chan: 'auto'`, commit `ada305d`): scans outward from each coarse-channel DC bin on the locally MAD-normalized time-averaged profile using `get_signal_extent` (plus `padding` channels) to replace broad FFT leakage skirts instead of a fixed bin count.

## 5. Deferred items and caveats

`hyperseti_check_config` warns against combining `[sk, iqrm]` on the same SK statistic or running SumThreshold along the time axis (which flags channels crossed by slowly drifting signals). Three extensions from the schema v2 plan remain deferred (not yet implemented): time-range preflags (requiring sample-count S/N calibration in the dedoppler kernel), `flagging.action: zero` (requiring safeguards against excising steady tones), and `preprocess.block_sk.flag` subband masking.

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on `DESIGN_NOTES.md`, `design/hyperseti_2.0.0_pr.md`, and commits `34f3cce`, `6db77fa`, `ada305d`, and `86e4b3e`.

## References

- Morello, V., Rajwade, K. M., & Stappers, B. W. (2022). 'IQRM: real-time adaptive RFI masking for radio transient and pulsar searches.' *MNRAS*, 510(1), 1393–1403.
- Offringa, A. R., de Bruyn, A. G., Biehl, M., et al. (2010). 'Post-correlation radio frequency interference classification methods.' *MNRAS*, 405(1), 155–167.
