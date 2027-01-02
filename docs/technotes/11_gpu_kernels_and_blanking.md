# GPU kernels and blanking

**kernel management, fused smearing–boxcar filtering, and iterative blanking**

*Note ID: TN-11 · Published: 17 April 2023 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Following the peak-finding comparison in [TN-05](05_peak_finding_comparison.md) and the Doppler-smearing analysis in [TN-06](06_doppler_smearing.md), `hyperseti` needed a production GPU architecture that could handle wide drift ranges without exhausting device memory or absorbing weak technosignatures into bright interference. This note documents four architectural choices introduced in April 2023 (`KernelManager`, `SmearCorrMan`, `SignalExtentMan`, and iterative track blanking) together with two later refinements (`drift_offsets` rounding and smearing-bias fixes). It is aimed at `hyperseti` developers maintaining the CUDA kernels and hitsearch stages.

The design keeps memory allocation constant across gulps, combines boxcar and Doppler-smearing filters into one calibrated pass, and rejects 2D connected-component hit grouping in favour of 1D peak finding with iterative track blanking.

## 2. Kernel workspace management

Allocating and freeing large CuPy arrays on every gulp fragments GPU memory and stalls the CUDA stream. `KernelManager` (`hyperseti/kernels/kernel_manager.py`) wraps each raw CUDA kernel (`DedopplerMan`, `SmearCorrMan`, `PeakFinderMan`, `SignalExtentMan`, and `BlankHitsMan`) with persistent device workspaces.

Each manager allocates its output and scratch buffers once in `init()` and reuses them across all gulps of matching shape. When a trailing gulp is narrower than `gulp_size`, the manager resizes or slices without reallocating the larger pipeline buffers. On the Voyager 1 test file ($16 \times 1 \times 1\,048\,576$ channels, `stepped` plan, $\pm 10\text{ Hz\,s}^{-1}$), a single $2^{18}$-channel dedoppler plane occupies 204 MB; reusing that workspace across gulps and blanking iterations avoids repeated multi-hundred-megabyte allocations.

## 3. Fused smearing and boxcar filtering

In earlier prototypes, searching multiple signal widths (`n_boxcar`) re-ran the full dedoppler kernel for every width, and combining boxcar trials with `apply_smearing_corr=True` broke S/N calibration. Because a 1D boxcar along frequency commutes with the linear shift-and-sum dedoppler operator, `hyperseti` runs the dedoppler kernel once per gulp and applies both filters directly to the dedoppler plane (`apply_matched_filter`, `SmearCorrMan`).

For a signal-width boxcar of $B$ channels and a drift-row smearing width of $S = \lfloor |\Delta t\,\dot{f}/\Delta f| \rfloor$ channels, the combined filter is their discrete convolution: a symmetric trapezoid of length $L = B + S - 1$ with weights $w_k = \min(k + 1, B, S, L - k)$. Dividing the filtered sum by $\sqrt{\sum_k w_k^2}$ (`filter.boxcar_smear_sumsq`) keeps white Gaussian noise at unit variance for any combination of $B$ and $S$. On the Voyager 1 carrier, enabling the smearing correction raises the recovered S/N from 788 to 1064, close to the ideal local matched-filter value of 1053.

## 4. Drift-path rounding and iterative blanking

Three implementation details govern hit accuracy and multi-signal recovery:

1. Half-away-from-zero drift offsets: early kernels truncated `shift * t / T` to an integer. For shifts of $\pm 1$, truncation yielded 0 at every timestep, making shifts $-1, 0, +1$ identical; on descending-frequency GBT files, every stationary tone was misreported at $-\Delta\dot{f}$ and bypassed zero-drift filters (affecting 36% of hits on one MLC scan). Every kernel (`dedoppler`, `blank_hits`, `hit_features`, and `dedoppler_cpu`) now shares `drift_offsets`, rounding `shift * t / (N_time - 1)` half away from zero so every integer shift traces a distinct path.
2. Signal extent measurement: `SignalExtentMan` scans outward from each peak at its detected drift rate until the S/N drops below half the threshold (floored at $5\sigma$, capped at 512 channels per side), recording `extent_lower`, `extent_upper`, and `signal_extent`.
3. Iterative blanking instead of 2D connected components: as recorded in `DESIGN_NOTES.md`, pipelines such as `bliss` collapse 2D connected components in `(drift, frequency)` space into one hit. That merges faint technosignatures whose butterflies touch bright radio frequency interference (RFI), and merges neighbouring islands at steep drift rates. Instead, `hyperseti` finds 1D peaks spaced by `min_fdistance` (default `ceil(1.25 × max_drift_channels)`), blanks each hit's drift path in the input spectrogram across `[extent_lower − padding, extent_upper + padding]`, and re-searches up to `max_iter` passes (default 16, padding 8; previously 4).

## 5. Limitations and trade-offs

Iterative blanking removes arbitrary time-varying or curved interference cleanly, because zeroing the track removes all RFI energy regardless of its amplitude profile. Its main trade-off is geometric: a weaker signal running parallel within the blanking margin or crossing bright RFI at a shallow angle loses too many valid samples and is masked out. For bright, steady carriers, targeted local deconvolution (analysed in [TN-22](22_dedoppler_deconvolution.md)) can recover those hidden companions before blanking runs; dense periodic frequency combs are addressed separately by comb-aware blanking in [TN-20](20_comb_aware_blanking.md).

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on `hyperseti` commits `fd38ce0`, `63bf461`, `3490650`, `53ffe48`, `86e4b3e`, and `DESIGN_NOTES.md`.
