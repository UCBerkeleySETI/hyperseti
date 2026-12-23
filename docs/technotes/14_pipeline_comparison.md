# Cross-pipeline comparison

**`hyperseti`, `turboSETI`, `seticore`, `seticore2`, and `bliss`**

*Note ID: TN-14 · Published: 20 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Comparing narrowband SETI search codes is error-prone unless every pipeline runs on identical data with matched drift limits, S/N thresholds, and an independent spectrogram reference. This note summarizes the five-pipeline capability audit and empirical benchmarks built in December 2026 (`compare/CAPABILITIES.md` and `compare/results/`) covering `hyperseti`, `turboSETI` (2.3.2), `seticore` (1.0.6), `seticore2` (1.0.6, branch `sc8`), and `bliss` (0.0.1rc8). It is aimed at survey scientists and developers interpreting differences in hit counts, S/N calibration, and resource usage across pipelines.

## 2. Why reported S/N and drift rates differ across codes

Three methodological differences explain most apparent discrepancies between pipelines:

1. Five incompatible S/N definitions: `turboSETI` and `seticore` normalize every drift row by the median and 5–95% standard deviation of zero-drift column sums across an entire coarse channel. Because that spread includes the polyphase filterbank (PFB) bandpass shape, their reported S/N is roughly $5\times$ lower than a local matched filter on bright signals. `hyperseti` and `bliss` normalize per pixel on unflagged channels, approaching an ideal local matched filter, while `seticore2` flattens the spectrum and interpolates sigma-clipped statistics across 128 subbands. Cross-code S/N comparisons must therefore be normalized against an independent local reference (`compare/analysis/reference.py`).
2. Drift-grid definitions: Taylor-tree codes (`turboSETI`, `seticore`, `seticore2`) pad the time axis to $2^n$ and step by $\Delta f / [(N_{2^n} - 1)\Delta t]$, whereas `hyperseti` and `bliss` do not pad time. On Voyager 1 (16 integrations, fit drift $-0.372\text{ Hz\,s}^{-1}$), `hyperseti` reports $-0.3635\text{ Hz\,s}^{-1}$ while `turboSETI`/`seticore`/`seticore2` report $-0.3571\text{ Hz\,s}^{-1}$ and `bliss` reports $-0.3674\text{ Hz\,s}^{-1}$.
3. Hit grouping and desmearing: `hyperseti` and `seticore2` apply Doppler desmearing by default, recovering faint wide sidebands that `turboSETI` and `seticore` miss. Meanwhile, `bliss` uses 2D connected components (which can merge overlapping footprints) and pre-dedoppler SK flagging, whereas `hyperseti` uses 1D peak finding with iterative track blanking and path-based `ddsk` (see `DESIGN_NOTES.md` and [TN-11](11_gpu_kernels_and_blanking.md)).

## 3. Quantitative benchmark results

All five codes were run with matched settings ($\pm 4.0\text{ Hz\,s}^{-1}$ maximum drift, S/N threshold 10) on the single-coarse-channel GBT Voyager 1 observation (`59046_80036`) and on two six-scan 64-coarse-channel GBT L-band cadences (`lband_clean`, node `blc44`; `lband_rfi`, node `blc43`). Table 1 compiles the single-scan Voyager 1 results, and Table 2 summarizes the L-band scan benchmarks (post-optimization `lband_clean_v2` and `lband_rfi_v2`).

| Metric (Voyager 1, 1 coarse ch, $\pm 4\text{ Hz\,s}^{-1}$) | `hyperseti` | `turboSETI` | `seticore` | `seticore2` | `bliss` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Consensus signals found (of 5) | 5 | 3 | 3 | 5 | 3 |
| Carrier S/N (ideal local $\approx 1053$) | 1067 | 193 | 193 | 251 | 1077 |
| Carrier drift ($\text{Hz\,s}^{-1}$; fit $-0.372$) | $-0.3635$ | $-0.3571$ | $-0.3571$ | $-0.3571$ | $-0.3674$ |
| GPU wall time (s) | 6.9 (5.2 start-up) | 6.8 (5.7 start-up) | 0.83 | 1.08 | 1.82 |
| Peak GPU memory (MB) | 612 | 518 | 328 | 458 | 10 682 |

*Table 1. Voyager 1 single-coarse-channel comparison (`compare/results/voyager/report.md`). Only `hyperseti` and `seticore2` detect all five Voyager 1 components (the carrier, two inner sidebands, and two outer 128-channel-wide sidebands T1 and T5).*

| Metric (64-coarse-ch L-band, per scan) | `hyperseti` (v2) | `turboSETI` | `seticore` | `seticore2` | `bliss` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `lband_clean_v2` wall time, scan 0014 / 0015 (s) | 23.0 / 18.6 | 55.1 / n/a | 10.6 / n/a | 20.2 / n/a | 89.0 / n/a |
| `lband_rfi_v2` wall time, scan 0014 (s) | 28.6 | 58.2 | 10.4 | 20.0 | 119.5 |
| `lband_clean_v2` hits, scan 0014 | 175 | 28 | 33 | 149 | 70 |
| Peak RSS memory (MB) | 991–1035 | 2215–2279 | 437 | 457 | 5404–5430 |
| Peak GPU memory (MB) | 644 | 518 | 328 | 458 | 10 682 |

*Table 2. Single-scan throughput and memory comparison on 64-coarse-channel GBT L-band HDF5 files (`compare/results/lband_clean_v2/report.md` and `lband_rfi_v2/timing.csv`). Dashes indicate scans not listed in the first-two-row summary excerpt; across all six `lband_clean_v2` scans, `hyperseti` averaged 19.1 s.*

Across all six scans of `lband_clean_v2` (clustered within 500 Hz and $0.1\text{ Hz\,s}^{-1}$), the five codes found 925 unique per-scan signal clusters. `hyperseti` agreed with at least one other code on 817 clusters, found 60 unique clusters (largely fainter or wide-boxcar hits recovered by iterative blanking), and missed only 15 clusters found by two or more other codes (down from 16 in v1, with spurious-artefact hits reduced from 163 to 60 after fixing DC-spike leakage, smearing drift bias, and `min_fdistance`).

## 4. Conclusions and caveats

After the `hyperseti` 2.0 optimizations documented in [TN-18](18_lband_performance_optimization.md), `hyperseti` matches `seticore2` in both completeness (5/5 Voyager 1 components and 817/832 multi-code L-band clusters) and wall-clock speed on clean L-band scans (~19 s vs ~20 s), while using $16\times$ less GPU memory than `bliss` (644 MB vs 10.7 GB) and offering full Python, multi-beam, and cadence-clustering support. `seticore` remains fastest (~10.5 s) because it omits desmearing, bandpass flattening, and SK diagnostics. Heavy-RFI scans (`lband_rfi_v2`) still slow `hyperseti` to ~28.8 s owing to dense frequency combs exhausting iterative blanking, which motivated the comb-aware blanking algorithm in [TN-20](20_comb_aware_blanking.md). Note that `.dat` output formats also differ across codes (`seticore2` and `bliss` write midpoint frequencies in `Uncorrected_Frequency`, whereas `hyperseti`, `turboSETI`, and `seticore` write start frequencies); `compare/analysis/hits_io.py` normalizes those conventions before matching.

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on `compare/CAPABILITIES.md`, `compare/results/voyager/report.md`, `compare/results/lband_clean_v2/report.md`, and `compare/results/lband_rfi_v2/timing.csv`.
