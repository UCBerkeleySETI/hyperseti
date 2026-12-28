# GBT L-band performance optimization

**performance profiling and optimization on GBT L-band observations**

*Note ID: TN-18 · Published: 22 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

Initial multi-pipeline benchmarks on 64-coarse-channel Green Bank Telescope (GBT) L-band observations (`lband_clean`, node `blc44`, 67 108 864 fine channels per scan) showed `hyperseti` taking 51.4–60.0 s per scan and 4.9 GB of host RAM, roughly $2.5\times$ slower than `seticore2` (20.2 s) and $10\times$ heavier in host memory. Profiling revealed that the dedoppler CUDA kernel itself was not the bottleneck: HDF5 chunk re-decompression, CPU-bound bandpass filtering, redundant GPU buffers, and host–device synchronizations dominated runtime. This note summarizes the optimizations landed in commit `6b1eb3d` (with follow-up fixes in `ada305d` and `86e4b3e`) and their measured speedups on GBT L-band data.

## 2. Five bottlenecks and fixes

Five targeted changes eliminated the bulk of the wall-time and memory overhead without changing search outputs (verified by 18 new regression tests in `test/test_perf_and_bugfixes.py`):

1. Lazy 128 MiB HDF5 chunk cache (`hyperseti/io/hdf5.py`): Breakthrough Listen `.h5` files use bitshuffle + LZ4 compression on chunks wider than a single gulp. Default `h5py` chunk caches (~1 MiB) evicted each chunk between gulps, forcing $5\times$ repeated decompression of the same data. Sizing `rdcc_nbytes` lazily to 128 MiB in `from_h5()` removed the redundant decompression passes and cut host RAM pressure.
2. GPU bandpass kernels (`hyperseti/kernels/median_filter.py`, `hyperseti/processing/preprocess/bandpass.py`, `hyperseti/processing/preprocess/normalize.py`): replaced host/generic moving-median passes with a bit-exact warp-level radix-select CUDA kernel (`median_filter_1d_gpu`) and an $O(N)$ prefix-sum moving average, while collapsing elementwise passes and device-to-host synchronizations inside `normalize()`.
3. Fused matched-filter and max-reduction kernel (`SmearCorrMan.reduce_max`, `smearMaxKernel`): fused Doppler-smearing/boxcar filtering directly with the per-channel max-over-drift reduction and updated `SignalExtentMan` to filter on the fly. This removed the 193 MiB filtered dedoppler workspace buffer and eliminated a separate `maxKernel` pass.
4. Hitsearch and feature extraction overhead (`hyperseti/processing/hitsearch/`): short-circuited track-overlap checks in `merge_hits()` when `boxcar < min_boxcar`, cached `sk_offset`, reused GPU hit indices across `ddsk` and extent extraction, and capped sample batching in `hit_features()` for high-$N_{\text{time}}$ inputs.
5. Auto gulp-size alignment (`_adjust_auto_gulp_size`): adjusted `gulp_size='auto'` slightly when overlap is non-zero so an integer number of gulps tiles `nfpc` cleanly without launching an extra trailing tail gulp.

During the same audit, a bug was fixed where the `ddsk`/`kurtosis` kernels and `dedoppler_cpu` omitted `normalize()`'s `time_offset`.

## 3. Measured L-band speedup and memory reduction

Table 1 compares `hyperseti` before (`lband_clean`, v1) and after (`lband_clean_v2` and `lband_rfi_v2`, post-`6b1eb3d`) across all six scans of each 64-coarse-channel GBT L-band cadence at $\pm 4.0\text{ Hz\,s}^{-1}$ and S/N threshold 10.

| Benchmark cadence (6 scans, 64 coarse ch) | Mean wall time (s) | Wall range (s) | Mean peak RSS (MB) | GPU memory (MB) |
| :--- | :---: | :---: | :---: | :---: |
| `lband_clean` (v1, `.fil`, before `6b1eb3d`) | 53.9 | 51.4–60.0 | 4903 | 770–808 |
| `lband_clean_v2` (v2, `.h5`, after `6b1eb3d`) | 19.1 | 17.9–23.0 | 993 | 644 |
| `lband_rfi_v2` (heavy RFI `blc43`, `.h5`) | 28.8 | 28.2–29.6 | 1027 | 644 |

*Table 1. Measured wall-clock time, host peak RSS, and GPU memory per 64-coarse-channel GBT L-band scan (`compare/results/lband_clean/timing.csv`, `lband_clean_v2/timing.csv`, and `lband_rfi_v2/timing.csv`).*

On `lband_clean`, wall-clock time fell by $2.8\times$ (from 53.9 s to 19.1 s, beating `seticore2`'s ~20.2 s on five of six scans), host peak RSS dropped $4.9\times$ (from 4.9 GB to 0.99 GB), and GPU VRAM dropped by 126–164 MB (to 644 MB).

## 4. Remaining bottlenecks

On the heavy-RFI band (`lband_rfi_v2`), per-scan runtime stays at 28.8 s (~10 s slower than `lband_clean_v2`) because dense frequency combs trigger all four iterative blanking passes on many gulps; comb-aware single-pass blanking ([TN-20](20_comb_aware_blanking.md)) targets that remaining gap. Python interpreter and CuPy start-up overhead (~3–5 s per CLI invocation) also dominates short single-coarse-channel files; batch or survey entry points amortize it across scans.

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on commit `6b1eb3d` and the `compare/results/lband_*` timing tables.
