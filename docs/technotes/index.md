# Technical notes

These notes record design decisions, benchmarks, and investigations made during `hyperseti` development since July 2021. Each note describes the code as it stood at its publication date, so function names, arguments, and defaults in earlier notes may since have changed. For current behaviour, see the usage and theory-of-operation pages.

| ID | Title | Published | Summary |
| :--- | :--- | :--- | :--- |
| TN-01 | [API approach (deprecated)](01_api_and_metadata.md) | 22 July 2021 | Early metadata and function-signature design later superseded by `DataArray`. |
| TN-02 | [Getting to know `DataArray`](02_the_data_array.md) | 23 July 2021 | Core `DataArray` container for dynamic spectra and dedoppler planes. |
| TN-03 | [Logging](03_logging.md) | 19 November 2021 | Module-level `Logbook` configuration and logger groups. |
| TN-04 | [Spectral kurtosis flagging](04_sk_flag.md) | 19 April 2022 | Per-channel spectral kurtosis estimator for identifying non-Gaussian RFI. |
| TN-05 | [Peak finding comparisons](05_peak_finding_comparison.md) | 26 April 2022 | Comparison of peak-finding approaches motivating iterative hit blanking. |
| TN-06 | [Doppler smearing](06_doppler_smearing.md) | 27 April 2022 | Intra-integration Doppler smearing sensitivity loss and boxcar correction. |
| TN-07 | [DDSK kernel](07_ddsk_dedoppler_spectral_kurtosis.md) | 29 April 2022 | Spectral kurtosis evaluated along dedoppler drift paths (`ddsk`). |
| TN-08 | [Current state of hyperseti, April 2022](08_current_state_2022.04.29.md) | 29 April 2022 | Development snapshot and deployment notes for `hyperseti` 0.0.6. |
| TN-09 | [Spectral kurtosis flagging revisited](09_sk_flagging_revisited.ipynb) | 18 March 2023 | Revised SK flag thresholds investigated on ATA Mars observations (Issue 73). |
| TN-10 | [Mars test dataset](10_mars_hyperseti_0p3.ipynb) | 20 March 2023 | High-drift-rate Mars verification tests for `hyperseti` 0.3.0. |
| TN-11 | [GPU kernel management, fused smearing–boxcar filtering, and iterative blanking](11_gpu_kernels_and_blanking.md) | 17 April 2023 | `KernelManager` workspaces, trapezoidal smearing–boxcar fusion, drift-path rounding, and 1D iterative blanking. |
| TN-12 | [Cadence event search, HDBSCAN RFI clustering, and rule-based screening](12_cadence_clustering_and_screening.md) | 17 December 2026 | `SeticoreEventSearch` vs four-stage midpoint HDBSCAN cadence clustering, combs, and YAML screening rules. |
| TN-13 | [Porting `hyperseti` to the CyberEther flowgraph model: a design study](13_cyberether_flowgraph_study.md) | 18 December 2026 | Stage mapping, batch-vs-streaming mismatches, and integration options for CyberEther 2.1.0. |
| TN-14 | [Cross-pipeline comparison: `hyperseti`, `turboSETI`, `seticore`, `seticore2`, and `bliss`](14_pipeline_comparison.md) | 20 December 2026 | Capability audit, S/N calibration differences, and Voyager 1 and GBT L-band benchmarks across five SETI codes. |
| TN-15 | [Pipeline-ordered configuration (schema v2) and Parquet hit databases](15_config_v2_and_parquet_hitdb.md) | 21 December 2026 | Schema-validated v2 YAML layout (`config_schema.yml`) and Hive-partitioned Parquet `.hitdb` storage benchmarks. |
| TN-16 | [Mask-aware bandpass normalization, GPU RFI flagging, and preflagging](16_normalization_and_gpu_flagging.md) | 21 December 2026 | Moving-median + MAD defaults, exact raw-power `time_offset`, GPU IQRM and SumThreshold, and preflag bands. |
| TN-17 | [Rest-frame frequency corrections: barycentric, LSRK, and multiplicative Doppler factors](17_rest_frame_corrections.md) | 21 December 2026 | Midpoint `f_corrected` convention, multiplicative barycentric–LSRK composition, and cross-tool consistency. |
| TN-18 | [Performance profiling and optimization on GBT L-band observations](18_lband_performance_optimization.md) | 22 December 2026 | HDF5 chunk caching, CUDA median/smear-max fusion, and the 2.8× wall-time and 4.9× RSS gains on L-band scans. |
| TN-19 | [AI agent integration and the `hyperseti-mcp` server](19_agent_support_and_mcp_server.md) | 22 December 2026 | `AGENTS.md`, Agent Skill, and the 19-tool `hyperseti-mcp` server architecture, GPU locking, and path sandboxing. |
| TN-20 | [Frequency-comb iterative blanking, morphology classification, and carrier identification](20_comb_aware_blanking.md) | 22 December 2026 | GPU log-ACF comb blanking with local-lattice and dual steady-ETI exemption gates (`comb.py`), Stokes-I morphology classification, and known-carrier identification (`classify.py`). |
| TN-21 | [Efficient Summation of Arbitrary Masks (ESAM) and potential applications in `hyperseti`](21_esam.md) | 22 December 2026 | Hash-consed dyadic mask trees, curved-drift/structured-signal search opportunities, and GPU tiling trade-offs. |
| TN-22 | [Deconvolution, compressed sensing, and Radon invertibility in dedoppler space](22_dedoppler_deconvolution.md) | 22 December 2026 | Radon/Hough/$(u, v)$ formalism, invertibility, and CLEAN/FISTA/MEM benchmarks on synthetic data and Voyager 1. |

```{toctree}
:maxdepth: 1
:hidden:

01_api_and_metadata
02_the_data_array
03_logging
04_sk_flag
05_peak_finding_comparison
06_doppler_smearing
07_ddsk_dedoppler_spectral_kurtosis
08_current_state_2022.04.29
09_sk_flagging_revisited
10_mars_hyperseti_0p3
11_gpu_kernels_and_blanking
12_cadence_clustering_and_screening
13_cyberether_flowgraph_study
14_pipeline_comparison
15_config_v2_and_parquet_hitdb
16_normalization_and_gpu_flagging
17_rest_frame_corrections
18_lband_performance_optimization
19_agent_support_and_mcp_server
20_comb_aware_blanking
21_esam
22_dedoppler_deconvolution
```
