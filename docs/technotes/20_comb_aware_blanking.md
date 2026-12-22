# Comb-aware iterative blanking and signal morphology classification

*Note ID: TN-20 · Published: 22 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Standard 1D iterative blanking with non-maximum suppression (`min_fdistance`) removes at most one hit per suppression window per iteration. Dense narrowband frequency combs (such as 1 kHz global navigation satellite system (GNSS) pseudo-random noise combs or 100 Hz geostationary satellite combs) pack 3 to 35 teeth inside a single suppression window. They exhaust `hitsearch.iterative_blanking.max_iter` (default 4) while leaving dozens of unblanked butterfly wings that hide weaker crossing signals and slow heavy-RFI L-band scans ([TN-14](14_pipeline_comparison.md), [TN-18](18_lband_performance_optimization.md)). This note documents the comb-aware blanking stage (`hyperseti/comb.py`, `hitsearch.comb_blanking`) and its companion post-search morphology classifier (`hyperseti.classify`), aimed at `hyperseti` developers and survey operators.

## 2. Comb-aware iterative blanking algorithm

Comb-aware blanking runs inside `GulpPipeline` during each blanking iteration (`hitsearch.comb_blanking`, enabled by default in the working 2.0.0 branch; `comb_blanking: false` restores per-tooth blanking) and operates in five steps:

1. Same-drift hit clustering: groups hits whose drift-rate indices lie within `drift_tol_steps` (default 1) both within an iteration and across consecutive blanking iterations, triggering comb analysis once a cluster reaches `min_cluster_hits` (default 4).
2. Autocorrelation spacing estimation: runs a 1D FFT autocorrelation on the candidate dedoppler row to detect periodic combs and estimate their fundamental tooth spacing, applying sub-harmonic checks and weighted harmonic refinement.
3. Selective tooth harvesting (protecting independent technosignatures): harvests candidate teeth along the same drift row using two distinct safeguards so an independent steady narrowband signal sharing the comb's drift rate is never blindly blanked:
   - Periodic combs use a local-neighbour lattice filter, checking each tooth's spacing against its immediate neighbours so cumulative phase walk stays zero and off-lattice signals at the same drift rate remain untouched.
   - Non-periodic dense narrowband packs (such as multi-transponder FDMA or BeiDou carriers) apply a dual steady-ETI exemption gate: when the pack itself is time-varying (median path SK at least `min_pack_sk`), a tooth is harvested only if its path kurtosis exceeds `sk_gate` (default 4.0) or its radiometer-normalized temporal template projection exceeds `z_mod_gate` (default 3.0). Steady narrowband signals with low SK and uncorrelated time profiles are spared.
4. Blanked-pixel budget: caps total blanked pixels per gulp at `max_blank_frac` (default 0.35), with `padding` (default 3 channels per tooth) and `max_tooth_extent` (default 48 channels), ensuring comb blanking never blinds a gulp to crossing signals.
5. Representative hit collapse: blanks all harvested teeth in a single GPU pass and collapses the comb's member hits into one representative row annotated with `comb_n_teeth`, `comb_spacing_hz`, `comb_acf_r`, `comb_f_min`, `comb_f_max`, `comb_bw_hz`, `comb_tcorr`, and `comb_peak_cv` (registered in `hit_db_schema.yml`). Single hits receive `comb_n_teeth = 1` and `NaN` for comb-only metrics.

Sparse multi-tone signals such as Voyager 1 (carrier plus two modulation sidebands) and clean bands stay below `min_cluster_hits` and pass through unchanged.

## 3. Post-search component grouping and morphology classification

A companion post-search stage (`classification`, `hyperseti.classify`, `hyperseti/catalogs/`) links cross-gulp comb segments and sparse same-drift tone sets (such as Voyager 1's carrier and $\pm 22.5\text{ kHz}$ sidebands, or M-FSK transmitters) into a shared `component_id`. Each component receives a physics-based Stokes-I morphology label (`signal_class`: `CW_TONE`, `IMPULSIVE_NARROWBAND`, `CARRIER_SIDEBANDS`, `M_FSK`, `PRN_CDMA_COMB`, `CLOCK_COMB`, `FDMA_MULTICARRIER`, `TDMA_BURST`, or `WIDEBAND_CONTINUUM`) and is matched against bundled (`satellites`, `spacecraft`) or user YAML/CSV carrier catalogues using multi-attribute physical constraints (`rfi_source`, `rfi_category`, `rfi_source_confidence`) so steady narrowband signals sitting inside an RFI frequency band are not falsely tagged by frequency alone.

## 4. Limitations and status

Comb-aware blanking and morphology classification are implemented and unit-tested (`test/test_comb_blanking.py`), while full-survey timing and completeness gains on the 64-coarse-channel `lband_rfi_single_node` cadence still need verifying in the cross-pipeline benchmark suite. Like standard blanking, comb blanking zeroes tracks in the spectrogram; recovering a faint parallel signal sitting directly inside a bright steady comb tooth's padding window still requires local deconvolution as analysed in [TN-22](22_dedoppler_deconvolution.md).

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on `hyperseti/comb.py`, `test/test_comb_blanking.py`, and `CHANGELOG.md`.
