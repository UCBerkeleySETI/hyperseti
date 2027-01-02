# GPU bitshuffle and LZ4 decompression

**direct HDF5 chunk decoding under the `DataArray` `space='gpu'` pattern**

*Note ID: TN-25 · Published: 2 January 2027 · Prepared with AI assistance (Gemini)*

## 1. Introduction

Breakthrough Listen archives high-resolution radio spectrograms as HDF5 files whose `data` dataset is compressed with bitshuffle and LZ4 (Masui et al. 2015; HDF5 filter `32008`). Because `h5py` and `hdf5plugin` decompress chunks on a single CPU thread, reading a compressed Green Bank Telescope (GBT) L-band scan caps out at about 0.9 GB/s of uncompressed `float32` data. Sizing the HDF5 chunk cache to 128 MiB in `from_h5()` ([TN-18](18_lband_performance_optimization.md)) stopped repeated chunk eviction across sub-coarse-channel gulps, yet host decompression still accounts for 20–30% of run time at `hyperseti`'s default gulp size of $2^{18}$ channels.

The `octodrift` search code (`torlakciksahin/octodrift`) showed that this bottleneck can be moved off the CPU by reading raw compressed chunk bytes directly from disk and decoding LZ4 and the bit-plane transpose in CUDA. Its loader, however, couples chunk indexing, pinned-buffer reuse, and double-buffered stream scheduling into a separate `GpuLoader` class that assumes single-beam data and block-aligned channel bounds. Here, we introduce GPU bitshuffle and LZ4 decompression inside `hyperseti` under the existing `DataArray.sel(..., space='gpu')` interface, so every slice, cutout, and pipeline search uses it transparently while the CPU-only surface remains free of CuPy imports. This note is written for `hyperseti` developers and users running searches on fast storage. It has three goals:

1. Specify the HDF5 bitshuffle and LZ4 layout, eligibility checks, and transparent fallback rules.
2. Document the `space='gpu'` architecture, the three CUDA kernels in `BitshuffleDecodeMan`, and the three-stage prefetcher in `search_gulps()`.
3. Measure throughput, end-to-end search speed, and device memory against the `h5py` CPU baseline, and state where GPU decompression helps and where it does not.

On 16 coarse channels of a warm-cached GBT L-band observation (1.07 GB uncompressed), direct `DataArray.sel(..., space='gpu')` throughput rises from 0.94 to 5.59 GB/s at $2^{20}$ channels (5.94×) and from 0.90 to 2.74 GB/s at $2^{18}$ channels with 192-channel overlap (3.04×). Inside `search_gulps()`, end-to-end wall time drops by 15–21% at $2^{18}$ channels and by 5–8% at $2^{20}$ channels across `ddsk`, `jetsum`, and `dedoppler`, with bit-exact `uint32` parity against `h5py`.

| Document | Title / role |
| :--- | :--- |
| [TN-02](02_the_data_array.md) | `DataArray` slicing and the `space` memory-space abstraction |
| [TN-11](11_gpu_kernels_and_blanking.md) | `KernelManager` workspace lifecycle for CUDA stages |
| [TN-18](18_lband_performance_optimization.md) | Lazy 128 MiB HDF5 chunk cache and earlier L-band profiling |
| [TN-24](24_jetsum_kernel.md) | `jetsum` dedoppler kernel and GBT L-band search timings |

*Table 1. Related `hyperseti` technical notes.*

## 2. Bitshuffle layout and eligibility

In the HDF5 filter `32008` format with LZ4 enabled, each chunk on disk starts with a 12-byte big-endian header: an 8-byte unsigned uncompressed chunk size in bytes followed by a 4-byte unsigned block size in bytes. The payload that follows is a chain of compressed blocks, each prefixed by its 4-byte big-endian compressed byte length. Within each block of $N_b$ little-endian `float32` samples (default $N_b = 2048$, or 8 KiB), bitshuffle transposes the $32$ bits of every sample into $32$ contiguous bit planes of $N_b / 8$ bytes before LZ4 compresses them.

Because the decoder bypasses the HDF5 filter pipeline, `BitshuffleReader` checks every dataset once before opening a raw file descriptor. A dataset is eligible only when all six conditions hold:

1. The dataset is three-dimensional, ordered `(time, beam_id, frequency)`, and chunked.
2. Its data type is little-endian `float32` (`<f4`).
3. Its sole HDF5 filter is `32008` with `cd_values[4] == 2` (LZ4 compression) and a block size $N_b$ divisible by 8.
4. Every bitshuffle block stays within a single `(time, beam_id)` row: either the chunk frequency width $c_f$ is divisible by $N_b$, or $c_t = c_b = 1$ and $c_f$ is divisible by 8. The second case allows a shorter trailing block (for example 1024 elements in older GBT channelizations of 1 033 216 or 999 424 channels).
5. All $\lceil N_t / c_t \rceil \lceil N_b / c_b \rceil \lceil N_f / c_f \rceil$ chunks are allocated in the file (checked via `dataset.id.chunk_iter`).
6. Every chunk has `filter_mask == 0`, meaning no chunk bypassed the filter.

Any dataset that fails one of these checks, or any slice whose step along any axis is not 1, falls back transparently to `h5py` followed by `cupy.asarray()`. The fallback logs its reason at `DEBUG` level so unexpected CPU reads are easy to diagnose.

## 3. Architecture under `space='gpu'`

Previously, `DataArray.sel(sel, space='gpu')` always indexed `self.data[slices]` on the CPU first and then copied the uncompressed NumPy array to the GPU. We replace that post-hoc cast with a three-line duck-typed hook in `hyperseti/core/data_array.py`: when `space == 'gpu'` and `self.data` defines `read_gpu(slices)`, `DataArray.sel()` delegates directly to it. `DataArray.close()` likewise closes `self.data` before closing `self.fh`. Because `sel_freq()` and `iterate_through_data()` both call `sel()`, they inherit GPU decompression without changes, and `DataArray` remains independent of HDF5, bitshuffle, and CuPy.

The implementation splits into four modules with strict CPU/GPU boundaries, summarized in Table 2.

| Module | Role | Imports CuPy |
| :--- | :--- | :--- |
| `hyperseti/core/data_array.py` | `read_gpu` dispatch in `sel()`, slice metadata helpers, `close()` hook | No |
| `hyperseti/io/bitshuffle.py` | `BitshuffleReader` (`chunk_iter`, `os.preadv`, extent coalescing, prefix cache) and `CompressedSlice` | No |
| `hyperseti/io/hdf5.py` | `HDF5DatasetProxy` returned by `from_h5(..., gpu_decompress='auto')` | Lazy (GPU reads only) |
| `hyperseti/kernels/bitshuffle.py` | `BitshuffleDecodeMan(KernelManager)` with `walk_chunks`, `lz4_blocks`, and `unshuffle_f32` | Yes |

*Table 2. Module layout and CuPy import boundaries for GPU bitshuffle decompression.*

In `hyperseti/io/hdf5.py`, `from_h5()` wraps `h5['data']` in `HDF5DatasetProxy` whenever `gpu_decompress` is `'auto'` (the default) or `True`; passing `gpu_decompress=False` exposes the raw `h5py.Dataset` for debugging and A/B benchmarks. All CPU reads (`proxy[slices]`, `np.asarray(proxy)`) pass straight to the underlying `h5py.Dataset` with its 128 MiB chunk cache intact, and `DataArray.fh` still holds the open `h5py.File`. `BitshuffleReader` is constructed lazily on the first `space='gpu'` access, so opening a file for header inspection, `HitBrowser`, or plotting incurs no `chunk_iter` scan.

This layout deliberately avoids four patterns from `octodrift`'s `GpuLoader`:

- No global mutable buffer pools or leaked file handles: each `HDF5DatasetProxy` or prefetcher owns its `PinnedHostBuffer` instances and closes its single read-only OS file descriptor deterministically.
- No stateful `prepare() -> finish()` closures with hidden buffer aliasing: `stage_gpu()` returns an immutable `CompressedSlice` value object, and one-shot `ds.sel(..., space='gpu')` returns an owned `cupy.ndarray`.
- No alignment or single-beam restrictions: arbitrary unaligned channel ranges (such as 192-channel or 512-channel gulp overlaps) and multi-beam `(T, B, F)` datasets decode directly on the GPU.
- No per-task `open()` calls: parallel extent reads issue lock-free `os.preadv` (falling back to `os.pread`) directly into pinned host `memoryview` slices.

## 4. CUDA kernels and streaming prefetch

### 4.1 Three-stage GPU decoder

`BitshuffleDecodeMan` inherits from `KernelManager` ([TN-11](11_gpu_kernels_and_blanking.md)), caches compiled `cupy.RawModule` objects per CUDA device ID for multi-GPU safety, and reuses workspace buffers (`packed`, `chunk_desc`, `planes`, per-block metadata arrays, and a 4-byte `bad` error counter) across slices. All GPU allocations happen on the default stream so running on a transfer stream never grows CuPy's per-stream memory pool.

Decoding a `CompressedSlice` runs three CUDA kernels in sequence:

1. `walk_chunks` (one thread per chunk, 64 threads per block) validates each 12-byte bitshuffle header when reading from byte 0, walks the 4-byte big-endian block-length chain on the GPU, and writes per-block offsets, compressed sizes, element counts, output row bases, and signed frequency offsets into device workspace. Out-of-slice blocks in multi-row or multi-beam chunks are marked with `block_elems[i] = 0` and skipped by later kernels.
2. `lz4_blocks` (one thread per block, 64 threads per block) decompresses each LZ4 block into `planes`, using `__funnelshift_r` word copies for the long literal runs typical of radiometer noise. Corrupt tokens, truncated match offsets, or length mismatches increment `bad` atomically.
3. `unshuffle_f32` (one CUDA block of 64 threads per bitshuffle block) transposes 32 bit planes into `float32` via `__uint_as_float`, preserving IEEE-754 bit patterns including `−0.0` and subnormals. Interior 8-channel groups take a branchless fast path, while boundary bytes straddling the slice edges `f = 0` or `f = out_F` write only in-range channels.

Moving the chunk walk onto the GPU mattered more than expected. An initial version walked block headers in Python on the CPU; across 16 coarse channels of $2^{20}$ channels, that loop took 177 ms (48% of total read time) and held the Global Interpreter Lock (GIL) in the prefetch thread. Running `walk_chunks` on the GPU cut `walk+meta` overhead from 177 to 5.3 ms and freed the GIL completely on whole-chunk reads.

For partial sub-chunk reads (such as $2^{18}$-channel gulps inside $2^{20}$-channel HDF5 chunks), `BitshuffleReader` still walks newly encountered blocks on the CPU with `struct.Struct('>I').unpack_from` to maintain an incremental prefix cache of block offsets per chunk. Sequential overlapping gulps therefore read each compressed block from disk once rather than re-reading from byte 0, and `stage()` trims `packed` to the exact end of the last needed block before copying to the GPU.

### 4.2 Three-way overlap in `search_gulps()`

In `hyperseti/pipeline/workers.py`, `_GulpPrefetcher` replaces `_read_gulp()` when `ds.data.can_gpu_read` is True. It allocates two `PinnedHostBuffer` slots, one `BitshuffleDecodeMan`, and a single background I/O thread, and reuses one non-blocking transfer stream per GPU from `hyperseti.utils.gpu.get_transfer_stream()`. While `GulpPipeline` searches gulp $i$ on the default stream, the transfer stream copies and decodes gulp $i + 1$ from one pinned slot, and the background thread runs `os.preadv` for gulp $i + 2$ into the other slot.

A CUDA event recorded on the default stream before launching each decode prevents the transfer stream from overwriting a recycled pool block still read by `GulpPipeline`. A second event recorded on the transfer stream signals completion of both DMA and `bad`-flag readback into pinned host memory, so the pinned slot and decoder workspace are reused only after the previous decode finishes and passes its integrity check.

## 5. Benchmarks and verification

All measurements ran on a dual-socket 28-thread Intel Xeon E5-2680 v4 (2.40 GHz, 184 GiB RAM) with an NVIDIA RTX A4500 GPU (20 470 MiB VRAM, driver 620.70.06), Python 3.12.16, `hyperseti` 2.0.0 (`dev-xmas26-sq1`), CuPy 14.3.0, `h5py` 3.16.0, `hdf5plugin` 7.1.0, and `jetsum` 0.5.0. The benchmark file is a real 64-coarse-channel GBT L-band observation (`blc44_guppi_59103_03070_DIAG_TIC159107668_0014.rawspec.0000.h5`, 3.23 GB on disk, shape `(16, 1, 67 108 864)`, chunk shape `(1, 1, 1 048 576)`, filter `32008` with 2048-element LZ4 blocks). The file resides on a 4.5 TB spinning SATA drive (`/dev/sdc`, Toshiba MD04ACA5), so benchmarks were warmed into the Linux page cache first to isolate decompression from HDD bandwidth.

### 5.1 Single coarse-channel kernel breakdown

Table 3 gives the median stage times over 7 runs to decode one coarse channel (49.33 MB compressed, 67.11 MB uncompressed, 8192 blocks). `BitshuffleDecodeMan` holds 116.0 MiB of device workspace for this slice (54 MiB packed buffer with 10% headroom, 64 MiB bit-plane buffer, and compact index arrays).

| GPU stage | Median time (ms) | Share of GPU decode (%) | Effective throughput (GB/s) |
| :--- | ---: | ---: | ---: |
| Host-to-device copy (49.33 MB packed) | 4.65 | 59.7 | 10.61 (packed) |
| `walk_chunks` (16 chunks, 8192 blocks) | 0.43 | 5.5 | – |
| `lz4_blocks` | 2.25 | 28.9 | 29.83 (uncomp.) |
| `unshuffle_f32` | 0.46 | 5.9 | 145.9 (uncomp.) |
| Total GPU decode | 7.79 | 100.0 | 8.61 (uncomp.) |

*Table 3. Median GPU stage times over 7 runs for one $2^{20}$-channel coarse channel of `blc44` (67.11 MB uncompressed) on an NVIDIA RTX A4500.*

PCIe transfer takes 60% of GPU decode time; the three CUDA kernels together finish in 3.14 ms (21.4 GB/s uncompressed).

### 5.2 Direct `sel(..., space='gpu')` throughput

Table 4 compares reading 16 coarse channels (1.074 GB uncompressed) directly to GPU memory via `DataArray.sel(..., space='gpu')` with `gpu_decompress=False` and `gpu_decompress=True`, taking the median and range across 5 warm-cache runs.

| Gulp layout (16 coarse ch, 1.074 GB) | CPU `h5py` median (range) | GPU median (range) | CPU rate (GB/s) | GPU rate (GB/s) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| $2^{20}$ channels, overlap 0 (16 gulps) | 1.140 s (1.122–1.267 s) | 0.192 s (0.189–0.193 s) | 0.94 | 5.59 | 5.94× |
| $2^{18}$ channels, overlap 192 (64 gulps) | 1.192 s (1.178–1.200 s) | 0.392 s (0.389–0.405 s) | 0.90 | 2.74 | 3.04× |

*Table 4. Wall time and uncompressed throughput for `DataArray.sel(..., space='gpu')` over 16 warm-cached coarse channels of `blc44` (median and min–max range over 5 runs).*

At $2^{20}$ channels, where `walk_chunks` eliminates CPU walking, `sel(..., space='gpu')` reaches 5.59 GB/s, nearly six times the CPU rate. At $2^{18}$ channels, the prefix walk on partial quarters and worst-case LZ4 read bounds (1012 MB read against 806 MB at $2^{20}$, or 26% extra bytes on the first pass through each quarter) keep throughput at 2.74 GB/s, still three times the CPU baseline.

### 5.3 End-to-end `search_gulps()` speed

Table 5 reports end-to-end `search_gulps()` times with `prefetch=True` over the same 16 coarse channels at ±4 Hz/s and S/N threshold 10, taking the median and range across 3 runs. Every configuration produced the exact same 45 hits under CPU and GPU decompression.

| Kernel | Gulp size (gulps, overlap) | CPU `h5py` median (range) | GPU median (range) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| `ddsk` | $2^{18}$ (80 gulps, ov 512) | 3.439 s (3.330–18.159 s) | 2.725 s (2.720–2.733 s) | 1.26× |
| `jetsum` | $2^{18}$ (80 gulps, ov 512) | 3.899 s (3.801–20.986 s) | 3.297 s (3.252–3.344 s) | 1.18× |
| `dedoppler` | $2^{18}$ (80 gulps, ov 512) | 3.190 s (3.189–3.211 s) | 2.561 s (2.541–2.603 s) | 1.25× |
| `ddsk` | $2^{20}$ (16 gulps, ov 0) | 1.627 s (1.622–1.694 s) | 1.550 s (1.544–1.596 s) | 1.05× |
| `jetsum` | $2^{20}$ (16 gulps, ov 0) | 2.138 s (2.118–2.344 s) | 2.010 s (1.997–2.016 s) | 1.06× |
| `dedoppler` | $2^{20}$ (16 gulps, ov 0) | 1.495 s (1.445–1.505 s) | 1.387 s (1.383–1.388 s) | 1.08× |

*Table 5. End-to-end `search_gulps(..., prefetch=True)` times on 16 coarse channels of `blc44` at ±4 Hz/s and threshold 10 (median and min–max range over 3 runs; 45 hits in every run). The first CPU trial at $2^{18}$ for `ddsk` (18.16 s) and `jetsum` (20.99 s) included a slow outlier.*

At $2^{18}$ channels, GPU decompression cuts total search time by 0.60–0.71 s per 16 coarse channels (about 2.4–2.8 s across a full 64-coarse-channel scan). At $2^{20}$ channels, `GulpPipeline` already takes 1.4–2.1 s while `h5py` decompresses 16 coarse channels in 1.14 s on the background thread, so CPU decompression was mostly hidden; three-way GPU overlap still trims 5–8% and removes the CPU core load.

### 5.4 Bit-exactness and test coverage

The test suite in `test/test_bitshuffle_gpu.py` checks `uint32`-view bit equality between `space='gpu'` and `space='cpu'` across seven HDF5 layouts: single-row $2^{16}$ chunks with 192-channel overlaps, small $2^{13}$ chunks, multi-row `(16, 1, 8192)` chunks, multi-beam `(8, 3, 32768)` and `(8, 2, 16384)` arrays, trailing partial blocks (`cc = 7168`, matching `cc % 2048 == 1024`), and non-divisible edge-padded datasets (`(15, 1, 50 000)` with `(8, 1, 16 384)` chunks), with planted `−0.0` and subnormal `float32` values. Additional tests verify `sel_freq()`, `iterate_through_data()`, strided-slice fallback, corrupt-block `ValueError` detection, `BitshuffleDecodeMan` workspace cleanup, Voyager 1 and synthetic `find_et()` hit-table parity (`atol=0, rtol=0`), and flat CuPy pool size across repeated searches. In the CPU-only `default` environment, `test_bitshuffle_gpu.py` and `test_cpu_only.py` pass (`8 passed, 11 skipped`), confirming that non-kernel modules import without CuPy. In the `gpu` environment, `test_bitshuffle_gpu.py`, `test_data_array.py`, `test_pipeline.py`, and `test_ux_plotting_browser.py` pass (`30 passed`).

## 6. Limitations

Four practical limits govern when GPU decompression delivers a large speedup:

- Storage bandwidth: on cold spinning disks (such as `/dev/sdc`, a 4.5 TB Toshiba MD04ACA5 SATA drive), sequential disk reads fall well below the ~0.9 GB/s single-thread CPU decompression rate and dominate both CPU and GPU paths. GPU decompression pays off on NVMe arrays, parallel filesystems (Lustre or GPFS), or cached data where storage exceeds ~0.9 GB/s.
- Search-bound regimes: when `GulpPipeline` runs slower than host `h5py` decompression (as at $2^{20}$ channels with `jetsum 0.5.0`'s unshared hybrid plan or dense multi-pass RFI blanking), prefetching already hides most host decompression, leaving a 5–8% gain.
- Device memory: `BitshuffleDecodeMan` holds 116.0 MiB of GPU workspace for a $2^{20}$-channel gulp, plus one extra double-buffered output gulp (64 MiB at $2^{20}$, 16 MiB at $2^{18}$) while overlapping decode with `GulpPipeline`. All workspace and pinned buffers are freed when `search_gulps()` returns.
- Format coverage: only little-endian `float32` HDF5 datasets compressed solely with filter `32008` (LZ4) and `filter_mask == 0` are decoded on the GPU. Integer filterbank files (`.fil`), uncompressed or `gzip` HDF5 files, `zstd` bitshuffle, and strided slices fall back silently to CPU reads. Multi-GPU `find_et(gpu_id=[0, 1])` has not been benchmarked on this single-GPU host.

## 7. Conclusions

Honouring `space='gpu'` at the HDF5 backing store lets `hyperseti` decode bitshuffle+LZ4 chunks directly on the GPU at 5.59 GB/s (8.61 GB/s inside the GPU) without introducing a separate loader API or breaking CPU-only installations. Moving chunk-header walking into a CUDA kernel and overlapping disk reads, transfer-stream decoding, and `GulpPipeline` yields a 1.18–1.26× end-to-end speedup at the default $2^{18}$ gulp size and 1.05–1.08× at $2^{20}$ channels, with bit-identical results.

We recommend keeping `gpu_decompress='auto'` (the default) in `from_h5()` and `load_data()`. Pass `gpu_decompress=False` to `from_h5()` when isolating I/O issues or running CPU-vs-GPU parity checks, and note that pairing GPU decompression with a newer `jetsum` build (which shares sums in the `hybrid` plan) or NVMe storage will widen the end-to-end gain further.

## Code and data availability

The implementation lives on branch `dev-xmas26-sq1` in `hyperseti/core/data_array.py`, `hyperseti/io/bitshuffle.py`, `hyperseti/io/hdf5.py`, `hyperseti/kernels/bitshuffle.py`, `hyperseti/utils/gpu.py`, and `hyperseti/pipeline/workers.py`, with unit and integration tests in `test/test_bitshuffle_gpu.py` and `test/test_cpu_only.py`. The Voyager 1 test file is part of the public Breakthrough Listen test dataset; the GBT L-band scan (`blc44_guppi_59103_03070_DIAG_TIC159107668_0014.rawspec.0000.h5`) is stored locally for benchmarking and is not distributed with `hyperseti`.

## Disclosure

This technical note was prepared with AI assistance using Gemini under human direction. The AI assistant also implemented the decoder, wrote the test suite, and ran the benchmarks reported here.

## References

- Masui, K., Amiri, M., Connor, L., et al. (2015). 'A compression scheme for radio data in high performance computing.' *Astronomy and Computing*, 12, 181–190. https://doi.org/10.1016/j.ascom.2015.07.002
- `octodrift` (version 0.1.0). GPU drift-rate search for radio SETI. https://github.com/torlakciksahin/octodrift
