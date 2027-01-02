# Technical notes

These notes record design decisions, benchmarks, and investigations made during `hyperseti` development since July 2021. Each note describes the code as it stood at its publication date, so function names, arguments, and defaults in earlier notes may since have changed. For current behaviour, see the usage and theory-of-operation pages.

| ID | Title | Published |
| :--- | :--- | :--- |
| TN-01 | [API approach (deprecated)](01_api_and_metadata.md) | 22 July 2021 |
| TN-02 | [Getting to know `DataArray`](02_the_data_array.md) | 23 July 2021 |
| TN-03 | [Logging](03_logging.md) | 19 November 2021 |
| TN-04 | [Spectral kurtosis flagging](04_sk_flag.md) | 19 April 2022 |
| TN-05 | [Peak finding comparisons](05_peak_finding_comparison.md) | 26 April 2022 |
| TN-06 | [Doppler smearing](06_doppler_smearing.md) | 27 April 2022 |
| TN-07 | [DDSK kernel](07_ddsk_dedoppler_spectral_kurtosis.md) | 29 April 2022 |
| TN-08 | [Current state of hyperseti, April 2022](08_current_state_2022.04.29.md) | 29 April 2022 |
| TN-09 | [Spectral kurtosis flagging revisited](09_sk_flagging_revisited.ipynb) | 18 March 2023 |
| TN-10 | [Mars test dataset](10_mars_hyperseti_0p3.ipynb) | 20 March 2023 |
| TN-11 | [GPU kernels and blanking](11_gpu_kernels_and_blanking.md) | 17 April 2023 |
| TN-12 | [Cadence clustering and screening](12_cadence_clustering_and_screening.md) | 17 December 2026 |
| TN-13 | [Porting `hyperseti` to CyberEther](13_cyberether_flowgraph_study.md) | 18 December 2026 |
| TN-14 | [Cross-pipeline comparison](14_pipeline_comparison.md) | 20 December 2026 |
| TN-15 | [Configuration v2 and Parquet hit databases](15_config_v2_and_parquet_hitdb.md) | 21 December 2026 |
| TN-16 | [Normalization and GPU RFI flagging](16_normalization_and_gpu_flagging.md) | 21 December 2026 |
| TN-17 | [Rest-frame frequency corrections](17_rest_frame_corrections.md) | 21 December 2026 |
| TN-18 | [GBT L-band performance optimization](18_lband_performance_optimization.md) | 22 December 2026 |
| TN-19 | [AI agent integration and MCP server](19_agent_support_and_mcp_server.md) | 22 December 2026 |
| TN-20 | [Comb-aware blanking and classification](20_comb_aware_blanking.md) | 22 December 2026 |
| TN-21 | [Efficient Summation of Arbitrary Masks (ESAM)](21_esam.md) | 22 December 2026 |
| TN-22 | [Dedoppler deconvolution](22_dedoppler_deconvolution.md) | 22 December 2026 |
| TN-23 | [L-band v2 cross-pipeline comparison at S/N > 12](23_lband_v2_cross_pipeline_comparison.md) | 23 December 2026 |
| TN-24 | [Joint boxcar and smearing search with jetsum](24_jetsum_kernel.md) | 24 December 2026 |
| TN-25 | [GPU bitshuffle and LZ4 decompression](25_gpu_bitshuffle_decompression.md) | 2 January 2027 |
| TN-26 | [Reorganizing hyperseti into layered subpackages](26_package_reorganization.md) | 2 January 2027 |

```{toctree}
:hidden:
:maxdepth: 1

TN-01: API approach (deprecated) <01_api_and_metadata>
TN-02: Getting to know DataArray <02_the_data_array>
TN-03: Logging <03_logging>
TN-04: Spectral kurtosis flagging <04_sk_flag>
TN-05: Peak finding comparisons <05_peak_finding_comparison>
TN-06: Doppler smearing <06_doppler_smearing>
TN-07: DDSK kernel <07_ddsk_dedoppler_spectral_kurtosis>
TN-08: Current state of hyperseti, April 2022 <08_current_state_2022.04.29>
TN-09: Spectral kurtosis flagging revisited <09_sk_flagging_revisited>
TN-10: Mars test dataset <10_mars_hyperseti_0p3>
TN-11: GPU kernels and blanking <11_gpu_kernels_and_blanking>
TN-12: Cadence clustering and screening <12_cadence_clustering_and_screening>
TN-13: Porting hyperseti to CyberEther <13_cyberether_flowgraph_study>
TN-14: Cross-pipeline comparison <14_pipeline_comparison>
TN-15: Configuration v2 and Parquet hit databases <15_config_v2_and_parquet_hitdb>
TN-16: Normalization and GPU RFI flagging <16_normalization_and_gpu_flagging>
TN-17: Rest-frame frequency corrections <17_rest_frame_corrections>
TN-18: GBT L-band performance optimization <18_lband_performance_optimization>
TN-19: AI agent integration and MCP server <19_agent_support_and_mcp_server>
TN-20: Comb-aware blanking and classification <20_comb_aware_blanking>
TN-21: Efficient Summation of Arbitrary Masks (ESAM) <21_esam>
TN-22: Dedoppler deconvolution <22_dedoppler_deconvolution>
TN-23: L-band v2 cross-pipeline comparison at S/N > 12 <23_lband_v2_cross_pipeline_comparison>
TN-24: Joint boxcar and smearing search with jetsum <24_jetsum_kernel>
TN-25: GPU bitshuffle and LZ4 decompression <25_gpu_bitshuffle_decompression>
TN-26: Reorganizing hyperseti into layered subpackages <26_package_reorganization>
```
