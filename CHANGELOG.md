# Changelog

All notable changes to `hyperseti` are documented in this file.

## [2.0.0] (unreleased)

### Package layout (breaking import paths)

- Subpackages (`hyperseti/`): modules are being grouped into subpackages, and imports from the old paths no longer work. Names imported from `hyperseti` itself (`hyperseti.find_et`, `hyperseti.DataArray`, `hyperseti.get_logger`, ...) are unchanged, as are logger names and search results.

| Old path | New path |
|---|---|
| `hyperseti.data_array` | `hyperseti.core.data_array` |
| `hyperseti.dimension_scale` | `hyperseti.core.dimension_scale` |
| `hyperseti.gpu` | `hyperseti.utils.gpu` |
| `hyperseti.log` | `hyperseti.utils.log` |
| `hyperseti.filter` | `hyperseti.utils.filter` |
| `hyperseti.utils` | `hyperseti.utils.timing` |
| `hyperseti.coarse_channel` | `hyperseti.observation.coarse_channel` |
| `hyperseti.barycentric` | `hyperseti.observation.barycentric` |
| `hyperseti.coarse_channel`: `telescope_id`, `TELESCOPE_IDS` | `hyperseti.observation.telescopes` |
| `hyperseti.screening`: `check_telescope` | `hyperseti.observation.telescopes` |
| `hyperseti.dedoppler`: `drift_offsets`, `drift_to_shift`, `drift_denominator`, `calc_delta_dd`, `calc_ndrift` | `hyperseti.utils.drift` |
| `hyperseti.hits`: `get_signal_extent` | `hyperseti.utils.extent` |
| `hyperseti.hits`: `get_signal_extents` | `hyperseti.processing.hitsearch` (`hyperseti.processing.hitsearch.extent`) |
| `hyperseti.rfi`: `sk_offset`, `n_accumulations` | `hyperseti.utils.stats` |
| `hyperseti.normalize`: `MAD_TO_STD` | `hyperseti.utils.stats` |
| `hyperseti.flagging`: `pad_flags` | `hyperseti.utils.masks` |
| `hyperseti.normalize` | `hyperseti.processing.preprocess` |
| `hyperseti.blanking`: `blank_edges`, `edge_channel_mask`, `remove_dc_spike`, `blank_extrema` | `hyperseti.processing.preprocess` |
| `hyperseti.blanking`: `blank_hits_gpu` | `hyperseti.processing.hitsearch` (`blank_hit` and `blank_hits` removed) |
| `hyperseti.preflag` | `hyperseti.processing.preprocess` |
| `hyperseti.flagging` | `hyperseti.processing.preprocess.flagging` |
| `hyperseti.kurtosis` | `hyperseti.processing.preprocess.flagging.kurtosis` |
| `hyperseti.rfi`: `block_sk` | `hyperseti.processing.preprocess` |
| `hyperseti.rfi`: `hit_features` | `hyperseti.processing.hitsearch` |
| `hyperseti.dedoppler` | `hyperseti.processing.dedoppler` |
| `hyperseti.kernels.jetsum_search` | `hyperseti.processing.dedoppler.jetsum` |
| `hyperseti.hits` | `hyperseti.processing.hitsearch` |
| `hyperseti.comb` | `hyperseti.processing.hitsearch.comb` |
| `hyperseti.classify` | `hyperseti.processing.classification` |
| `hyperseti.screening` | `hyperseti.processing.screening` |
| `hyperseti.pipeline`: `write_hit_output`, `stamps_filename` | `hyperseti.processing.output` |
| `hyperseti.survey`: `find_et_batch`, `iter_find_et` | `hyperseti.pipeline` |
| `hyperseti.survey`: `run_cadence` | `hyperseti.cadence` |
| `hyperseti.cadence_cluster` | `hyperseti.cadence.cluster` |
| `hyperseti.plotting`, `hyperseti.hit_browser` | `hyperseti.viz` |
| `hyperseti.findET`, `hyperseti.tsdat`, `hyperseti.convert`, `hyperseti.check_config` | `hyperseti.cli.findET`, `hyperseti.cli.tsdat`, `hyperseti.cli.convert`, `hyperseti.cli.check_config` |
| `hyperseti.io.hit_db`: `cmd_convert` (`hyperseti_convert_hitdb`) | `hyperseti.cli.convert_hitdb` |
| `hyperseti.io.load_config` (module and `hyperseti.io` config re-exports) | `hyperseti.config` |
| `hyperseti.mcp_server` (internals) | `hyperseti.mcp` (`hyperseti.mcp_server` retained as a facade) |
| `hyperseti.singletons` | `hyperseti.utils.log` |

- `hyperseti.config`: split into a subpackage (`defaults`, `schema`, `validation`, `migration`, `overrides`, `resolve`, `values`, `checks`). Public names are still imported from `hyperseti.config`. The schema file moved from `hyperseti/config_schema.yml` to `hyperseti/config/config_schema.yml`.
- `hyperseti.processing`: the processing steps, one subpackage per section of the config (`preprocess`, `dedoppler`, `hitsearch`, `classification`, `screening`, `output`). The bundled YAML files moved with their code: `flags/` to `processing/preprocess/`, `rules/` to `processing/screening/` and `catalogs/` to `processing/classification/`. They are still used by name.
- `hyperseti.pipeline` and `hyperseti.cadence`: split into subpackages. Public names are still imported from `hyperseti.pipeline` and `hyperseti.cadence`.
- Command-line tools: moved to `hyperseti.cli` (including `hyperseti_convert_hitdb` in `hyperseti.cli.convert_hitdb`). The commands keep their names, but an existing editable install must be reinstalled, because its scripts point at the old modules.
- Breaking API and helper cleanups: `hitsearch()` now returns an empty `pandas.DataFrame` (via `create_empty_hits_table()`) instead of `None` on zero hits; `cadence/hdbscan.py` scan midpoints (`t_mid`, `f_mid`) now use `0.5 * (n_time - 1) * tsamp` via `drift_denominator()`; removed unused/legacy helpers without shims (`utils/filter.py::boxcar_filter` and `matched_filter_norm`, `blank_hit`/`blank_hits`, legacy `hyperseti.io` config re-exports, silent `merge_boxcar_trials` kwarg swallow, `PlotAxes['f_mid_mhz']`, and private telescope aliases).

### Comb blanking: members of a pack must belong to it

- Non-periodic dense packs (`comb.temporal_pack_gate`): fixed unrelated signals being collapsed into one "comb" hit, or blanked before they were found. Any peak that varied in time could join a pack with the same drift rate from anywhere in the gulp. Candidates must now lie within `hitsearch.comb_blanking.max_pack_gap_hz` (5 kHz) of each other, and each such group must share a time profile (`min_pack_coherence`, 0.4; `comb.coherent_group_mask`). In an injection test on real L-band noise, 22 comb rows spanning 500–710 kHz became none, and recovery with the jetsum kernel at threshold 10 rose from 775 to 817 of 1080 tones, the same as with comb blanking off. Dense RFI bands now give more hits.
- Later blanking iterations (`comb.harvest_comb_teeth`): new teeth are merged into an earlier comb hit only if their frequencies overlap or adjoin and, for periodic combs, the spacings agree. Before, a shared drift rate was enough, and the second comb had no hit of its own.

### Lorentzian matched-filter bank (`dedoppler.jetsum.lorentzian`)

- Lorentzian bank search (`dedoppler.jetsum.lorentzian`, `hyperseti/kernels/jetsum_search.py`): added support for `jetsum.LorentzianPlan` to search spectrally broadened drifting signals with a bank of unit-L2 Lorentzian templates (`widths: [1, 3, 8, 20, 50, 120]`, `width_tol: 0.03`) and exact smearing-aware noise normalization (`jetsum.filter_norms`). Off by default; mutually exclusive with `dedoppler.boxcar_search`. Automatically widens gulp overlap and injection slot spacing (`max_search_width`), computes Lorentzian-matched signal extents, and appears in `hyperseti_check_config` flow output.
- Blanking with the Lorentzian bank (`hyperseti/kernels/jetsum_search.py`): fixed S/N that was too low for signals that cross blanked samples, which could hide them from every blanking iteration after the first (11.8 instead of 15.7 with 7 of 16 integrations blanked). `JetsumMan` now passes the blanking mask to `LorentzianPlan`, and hit extents use the noise of the valid samples as well.
- Bad samples with the Lorentzian bank (`hyperseti/kernels/jetsum_search.py`): fixed a single NaN or infinite sample hiding all broad signals in the same chunk when `preprocess.normalize` is off. S/N along single tracks also leaves such samples out.
- `require_jetsum(lorentzian=True)` (`hyperseti/gpu.py`): raises a clear `ImportError` if the installed `jetsum` has no suitable `LorentzianPlan`, instead of an `AttributeError` during the search.

### Flagging methods, preflag lists, and rest frames

None of these changes affect the default search: with the default config, hit tables are identical to before apart from the new `f_corrected` column (checked on Voyager and setigen data for every preset and moved key).

- IQRM and SumThreshold flagging (`preprocess.flagging.method: iqrm | sumthreshold`, or in a list with `sk`): added two flagging algorithms. `iqrm` (Morello et al. 2022) runs a locally adaptive outlier test on a per-channel statistic (`statistic: sk`, log2 SK tested in both tails, or `cv`), ported step for step from the reference `iqrm` package with vote counting vectorized for CuPy and tested for an identical mask. `sumthreshold` (Offringa et al. 2010) runs on the residual from a moving-median bandpass with one CUDA kernel per window size (`hyperseti/kernels/sumthreshold.py`; NumPy on CPU) and flags channels with more than `max_frac_chan` of their samples flagged along `axes: frequency` (default), `time`, or `both`. On the Voyager file (1 048 576 channels), IQRM flags 2.1% of channels (`sk`) or 1.1% (`cv`), close to its 0.7%-per-run rate on pure noise, and SumThreshold flags 309 channels; each takes about 0.1–0.2 s on the GPU. `hyperseti_check_config` now warns about `[sk, iqrm]` on SK and about SumThreshold along time, and `sk` and `iqrm` are skipped for single spectra (`flagging.NEEDS_TIME_STEPS`).
- Preflag ranges and flag files (`preprocess.preflag.ranges`, `preprocess.preflag.file`, `hyperseti.preflag`): added support for preflagging known-bad frequency bands, inline (`[{f_lo, f_hi, name}]`, MHz) or from YAML and CSV flag files; flagged bands are excluded from statistics and zeroed like coarse-channel edges. Added the bundled `gbt_known_rfi` list with the four bands seticore2 rejects outright (the `reject: true` regions of `gbt_seticore2`). Ranges are validated in the config (`f_lo <= f_hi`, known keys), and list options in the schema can now declare `items`.
- Rest-frame frequencies (`output.rest_frame`, `--rest-frame`): `find_et` now adds `f_corrected`, computed from `f_start` in `output.rest_frame` (barycentric by default, at the observation midpoint), and records the frame and `v_corr` in `hits.attrs` and in the hit database. When the correction cannot be computed (no source position, as for setigen data), `f_corrected` equals `f_start` and the frame is recorded as topocentric; `.dat` `Corrected_Frequency` reuses the column. `tsdat`, `hsconvert`, and `findET` now accept `--rest-frame barycentric|topocentric` (alias `--restframe`; `--no-barycentric` still works), and `write_dat`, `convert`, and `HitBrowser.to_dat` accept `rest_frame=`. Added `barycentric.REST_FRAMES`, `rest_frame_velocity`, `rest_frame_frequency`, and `add_rest_frame` (a geocentric frame is not planned).
- LSRK rest frame (`output.rest_frame: lsrk`, `--rest-frame lsrk`): added the kinematic local standard of rest as defined by astropy's `LSRK` frame (barycentre moving at 20 km/s towards RA 18h, Dec +30 deg, B1900) and `barycentric.lsrk_offset_velocity`. The barycentric and LSRK Doppler factors are multiplied rather than adding velocities: for Voyager (barycentric `v_corr` −14.689 km/s, LSRK offset +18.644 km/s), adding velocities would shift frequencies by 25 Hz (about 9 channels).

### Configuration (schema v2)

The config layout now follows the pipeline: sections and the steps inside them appear in run order, every optional step has `enabled`, and each step with alternative algorithms has a `method` key and one options block per method. Search results are unchanged, verified by a golden test (`test/test_config_v2_pipeline.py`) on Voyager and setigen data for every config and preset. Every older key still works with one `DeprecationWarning` naming the new key, and configs stored in hit databases are converted when read.

- Config layout (phase 2): reorganized sections into `pipeline`, `observation`, `preprocess`, `dedoppler`, `hitsearch`, `screening`, and `output`.
  - `observation`: added `telescope` and `nfpc`, replacing `output.telescope`, `screening.telescope`, `preprocess.dc_spike.nfpc`, and `preprocess.blank_edges.nfpc`; conflicting old copies raise an error, and `nfpc` now also sets the gulp layout.
  - `preprocess`: ordered steps as `preflag` (with `edges`, replacing `blank_edges`), `dc_spike`, `flagging` (replacing `sk_flag`), `normalize`, `blank_extrema`, and `block_sk`.
  - `preprocess.flagging`: added `enabled`, `method` (`sk` or a list whose flags are combined), `padding` (replacing `pad_mask: true` with any channel count), `action` (`mask`), and an `sk` options block (`n_sigma` remains an input shorthand for both thresholds), backed by the new `hyperseti.flagging` package (`FLAGGING_METHODS`, `pad_flags()`).
  - `preprocess.normalize`: renamed `noise_model` to `method`, added `enabled` (still accepting the `normalize` boolean shorthand), and moved `preprocess.bandpass` here with `enabled`, `method`, and per-method blocks: `moving_median: {n_points, window_size}`, `moving_average: {n_points, window_size, n_iter, clip_sigma}`, and `poly: {order}`. `bandpass.method: null` migrates to `enabled: false`, or `method: poly` when `poly_order` was above 0.
  - `dedoppler`: added `boxcar_search: {enabled, n_trials}` (was `pipeline.n_boxcar`; off by default and mostly superseded by `dedoppler.apply_smearing_corr`), because the widths are part of the filter summed along each drift path, and the `jetsum` kernel searches them in the same pass as the drift rates. Earlier development builds had it at `hitsearch.boxcar_search`, which still works with a `DeprecationWarning`.
  - `hitsearch`: moved `merge_duplicates` (was `pipeline.merge_boxcar_trials`) and `iterative_blanking` (was under `pipeline`) into `hitsearch`.
  - `output`: replaced `barycentric: true | false` with `rest_frame: barycentric | topocentric`, added `stamps.enabled` (also writes `<output stem>.stamps.h5` alongside any output type), and added `hit_database.overwrite_obs` (used by `find_et`, `find_et_batch`, `run_cadence`, and `findET --no-overwrite-obs` when not given explicitly).
  - Presets: updated `wideband` to set `dedoppler.boxcar_search: {enabled: true, n_trials: 10}`.
- `GulpPipeline.preprocess()`: refactored to call one method per step (`_preflag`, `_dc_spike`, `_flag`, `_normalize`, `_blank_extrema`, `_block_sk`), each reading only its own config node.
- Flat overrides (`hyperseti/config.py`): kept existing names (`n_boxcar`, `noise_model`, `sk_flag`, `blank_edges`, `bandpass`, `poly_fit`, ...) mapped to the new keys, and added `rest_frame`, `telescope`, `nfpc`, `flagging`, `normalize`, `boxcar_search`, `iterative_blanking`, `stamps`, and `merge_duplicates`.
- Config warnings (`hyperseti/config.py`): now warn when a disabled step has changed options (for example, `boxcar_search.n_trials` with `enabled: false`), and emit only one warning for a 1.x key moved twice.
- Example configs: updated `examples/parkes_uwl.yaml` and the bundled Voyager test config to the new layout.

The remaining entries in this section are from phase 1 (new machinery under the previous layout):

- Derived values (`auto`): replaced `null` with `'auto'` for values derived from the data or header (`dc_spike.nfpc`, `dc_spike.dc_bin`, `bandpass.window_size`, `blank_edges.nfpc`, `dedoppler.min_dd`, `hitsearch.min_fdistance`, `screening.telescope`, and `output.telescope`, joining `gulp_size`, `n_overlap`, and `dc_spike.enabled`). `null` remains an input alias for these keys and means 'none' elsewhere; added `hyperseti.config.is_auto()` and `none_if_auto()`.
- Schema version 2 (`config_schema.yml`): added the `auto` field type and per-algorithm `methods:` blocks selected by `method` (a name or list), supported across the validator, `schema_defaults()`, `schema_node()`, renderer, and warnings.
- Migrations (`migrate_config()`, formerly `_normalize_config_input`): replaced ad-hoc logic with table-driven `LEGACY_MOVES` and `SHORTHANDS`, and migrated older configs stored in hit databases on read (`HitDatabase.get_obs_config()`).
- Dotted-key overrides (`findET`, `hyperseti_check_config`, `find_et()`, `resolve_config()`): added `--set KEY=VALUE` and `set_values=` to set any option by dotted key, including legacy keys and shorthands.
- No-op warnings (`config_warnings()`): added warnings for settings with no effect (unused bandpass options, preprocessing options with `normalize: false`, screening rules requiring disabled `block_sk` or `ddsk`, and changed unused method blocks), shown by `hyperseti_check_config` and logged by `find_et`.
- `hyperseti_check_config`: added a `flow:` line summarizing the active steps, folded disabled steps and unused method blocks (`--all` expands everything), and added `--explain KEY` and `--template`.
- `dedoppler()` and `dedoppler_cpu()`: now accept `min_dd='auto'`.
- `test_find_et`: removed the unused `preprocess.n_poly` key, which the pipeline never read and the schema rejects.

### Hit databases: Parquet

- Parquet hit databases (`hyperseti/io/hit_db.py`): new hit databases are now directories holding a `_hitdb.yaml` manifest and one Hive-partitioned Parquet file per observation (`obs_id=<URI-encoded obs_id>/hits.parquet`), readable directly by pandas, pyarrow, DuckDB, Polars, or R with `obs_id` as a column. Columns preserve schema dtypes with descriptions and units in Arrow field metadata, provenance and pipeline config live in footer metadata (`hyperseti.<name>`), and atomic temporary-file renames prevent partial reads. In a synthetic benchmark (32 columns), reading or querying all hits was about 10× faster (2000 observations × 200 hits: 1.5 s instead of 15 s); size dropped from 244 MB to 104 MB for many small observations, but grew by about 20% for 200 observations × 20 000 hits of random values.
- HDF5 compatibility (`hyperseti/io/hit_db.py`): kept full support for existing HDF5 databases and new HDF5 databases created with a `.h5` or `.hdf5` extension or `HitDatabase(..., format='hdf5')`. Added `db.format` (`db.h5` is `None` for Parquet) and `hyperseti_convert_hitdb` / `convert_hit_database()` to convert between formats while preserving metadata.
- Breaking changes (`HitDatabase`, `findET`, `find_et`): `findET -o survey.hitdb` and `find_et(..., filename_out='x.hitdb')` now create a directory rather than a single file. Changed `add_obs(compression=...)` default to `'auto'` (`zstd` for Parquet, `lzf` for HDF5); added `mode='x'`, `format=`, `get_obs(..., columns=)`, and `to_dataframe(..., columns=)` (filling missing per-observation columns with nulls).
- Dependencies (`pyproject.toml`): added `pyarrow>=14`.

### Packaging and CI

- Dependencies (`pyproject.toml`): added `jetsum>=0.5.0`, the default search kernel. It is not on conda-forge, so the conda package needs `pip install jetsum` as well.
- Packaging (`pyproject.toml`): migrated from Poetry to PEP 621 `[project]` metadata with `hatchling` and PEP 735 dependency groups (`test`, `docs`, `dev`), keeping the CUDA extras (`cuda11`, `cuda12`, `cuda13`, `gpu`) and `capnp` unchanged so `pip install hyperseti[cuda12]` still works.
- Development environments (`uv`, `pixi`): added `uv.lock` and `pixi.lock` so `uv sync` / `uv run pytest` and `pixi run test` / `pixi run -e gpu test` / `pixi run -e docs docs` work from a clone; the pixi `gpu` environment installs CuPy and CUDA 12 libraries from conda-forge.
- CI (`.github/workflows`): replaced `pytest-cov.yml` (Python 3.7–3.9) and `test_push.yml` with CPU tests on Python 3.11–3.13 via uv (`test/conftest.py` skips GPU-only modules without CuPy), full GPU tests on the self-hosted `nvidia-gpu` runner via pixi, docs builds, PyPI trusted publishing on GitHub releases, Docker image builds, and Dependabot updates.
- Docker (`Dockerfile`): updated the image to `nvidia/cuda:12.6.3-runtime-ubuntu24.04` installing hyperseti from `uv.lock`, replacing the CuPy 9 image that installed turbo_seti files.
- Docs, conda, and coverage config: updated Read the Docs to install the `docs` group from `uv.lock` (removing `docs/requirements.txt`), updated the conda recipe to read `[project]`, and moved coverage settings from `.coveragerc` into `pyproject.toml`.
- Wheel (`.gitignore`): the built wheel now contains `version.py`; without it, the installed package could not be imported.
- Conda recipe: added `pyarrow` and the `hyperseti_check_config`, `hyperseti_convert_hitdb`, and `hyperseti-mcp` commands.
- CI: the CPU and GPU workflows now also run the MCP server tests.

### Fixes

- Hit database privacy (`hyperseti/io/hit_db.py`): stopped recording username, host name, and working directory by default (`add_obs(..., include_user=True)` and `generate_metadata(include_user=True)` restore them), and added `add_obs(..., store_path=False)` to omit the input file's directory.
- `HitDatabase.browse_obs()`: now falls back to the stored input directory when the file is not in `data_dir`.
- `HitBrowser.view_hit(overlay_nearby=True)`: fixed MHz-versus-Hz comparison that missed nearby hits when the frequency axis was in Hz (setigen and injected data).
- `DataArray.metadata` and `from_metadata()`: fixed round-tripping of unevenly spaced scales such as the stepped-plan drift-rate axis, which previously rebuilt as all zeros.
- `None` overrides (`resolve_config`, `find_et`): fixed `screening=None` to turn screening off and `min_dd=None`, `min_fdistance=None`, and `bandpass=None` to clear the setting instead of being ignored; `find_et` now forwards other keyword overrides (e.g. `min_dd`, `kernel`) and raises `ValueError` for unknown names.
- `normalize()`: now raises `ValueError` for an unknown `noise` estimator with every bandpass method.
- CPU `blank_hit()`: now follows `drift_offsets` like the GPU blanking and dedoppler kernels instead of truncating the offset at each time step.
- `kernels/peak_finder.py`: removed the unused `filter_adjacent_kernel`.
- Observation layout (`find_et`): `observation.nfpc` set in the config now reaches the `coarse_channel` columns and the `.dat` and `.hits` writers (`write_dat(nfpc=)`, `write_hits_capnp(nfpc=)`), which only saw the file header before.
- Early errors (`find_et`): a missing rule set or catalog, an unknown telescope or output type, and an existing observation with `overwrite_obs=False` are now reported before the search starts, not after it.
- Companion files (`find_et`): the `.yaml` and `.log` files are now written beside an output path that ends in a slash, not inside the hit database.
- Subband spectral kurtosis (`rfi.block_sk`): no longer fails when a gulp has fewer subbands than the dilation width.
- Kernel managers (`kernels/smear_corr.py`): fixed `info()` and `nbytes` after `reduce_max()`, and reuse after `free()`.
- `DataArray.close()`: no longer unmaps `.fil` files while slices still point to them, which crashed Python.
- `from_setigen` (`io/setigen.py`): uses the start time and source name of the frame, instead of 1970 and 'setigen data'.
- `write_hits_capnp` (`io/hit_writers.py`): fixed empty stamps when only the hit table knows the coarse channels.
- `write_dat` (`io/hit_writers.py`): `telescope=` now overrides a stored `f_corrected`.
- `.dat`, `.hits`, and stamps writers: replace the output file only once the new one is complete, and refuse to overwrite the input file.
- `HitDatabase`: keeps missing integers and booleans as missing (HDF5 stores those columns as floats) and raises `ValueError` when used after closing.
- `HitDatabase` (HDF5 layout): keeps the old observation if an overwrite fails, refuses HDF5 files that are not hit databases (opening one could modify the raw data), and rejects `/` in a new `obs_id`. Conversion to HDF5 stores `/` as `%2F`.
- `HitBrowser.filter()`, `summary()`, and hit plots: a missing `screen_pass` no longer counts as a pass.
- `HitBrowser.extract_hit()`, `view_hit()`: cutouts now include the last channel of the drift path, so they are one channel wider.
- `overlay_hits()`: drift paths on waterfalls now pass through the pixel centres; they were half a time step off.
- `plot_cadence_diagnostics`, `view_hits`: no longer leave an empty figure open after an error.
- `sigproc` (`thirdparty/sigproc.py`): names unknown header keywords in the error, fixes writing angle keywords, and removes `fix_header`, which failed for every type.
- `inject_signals`: accepts integer data and returns `float32`.
- `load_flag_file`: reads CSV files that start with a byte-order mark.
- `from hyperseti import *`: works without CuPy.
- Duplicate names (`find_et_batch`, `run_cadence`, `iter_find_et`): files that would be stored under the same name now raise `ValueError` before the search, instead of one replacing the other.
- `check_config_files()` (`config.py`): added a check of the rule sets, catalogs, flag files, and telescope names that a config refers to. `find_et` runs it before a search, and `hyperseti_check_config` exits with status 1 if it fails. An unknown telescope name is now always an error.
- Validation (`config.py`): rejects NaN, infinity, and scalar shorthands that have no meaning, such as `boxcar_search: 4`.
- `bandpass=True` and `bandpass=False` overrides: now accepted.
- `iter_find_et` (several GPUs): cancels the queued files after a failure.
- `run_cadence` (`survey.py`): rejects `on_error='skip'`, since a cadence needs every scan.
- `load_rules` (`screening.py`): checks the structure of rule sets, warns about unknown keys, and no longer confuses a directory with a bundled rule set of the same name.
- `--out-dir` (`findET`): warns when it has no effect (one input file, or `--cadence`).
- `find_et_cadence(db_out=)`: keeps the other observations in the database, which it used to delete, and takes `overwrite_obs`.
- `find_et_cadence`: checks the event search method, its options, and the scan names before searching.
- `check_cadence` (`cadence.py`): applies `rtol` to `foff`, so scans with different channel widths now raise an error.
- HDBSCAN cadence search (`cadence_cluster.py`): works around a scikit-learn `TypeError` with recent NumPy versions (seen with 2.4.6), and keeps the `comb_spacing_hz` values from comb blanking.
- `injection_recovery` with comb blanking (`hyperseti/injection.py`): places signals so that `hitsearch.comb_blanking` (on by default) does not merge them. Before, signals sat at regular intervals, so comb blanking could take them for a comb of interference: in one test, 1 of 300 signals at S/N 100 counted as recovered, and now all 300 do. Signals now have random, seeded intervals, and a gulp holds at most `min_cluster_hits - 1` signals (3 by default) with nearly the same drift rate, because comb blanking also merges bright, slowly drifting tones at irregular intervals. Tests with comb blanking on therefore take more batches, and results for a given seed differ from before. Added a warning and `df.attrs['n_lost_to_combs']` for injections lost on a merged hit.
- `find_et_batch` (`survey.py`): applies config options given as keyword arguments, including `set_values`, before the config is checked.
- Screening summaries (`findET`): a missing `screen_pass` value counts as neither pass nor fail, and is shown as `-`.
- Nullable columns (`io/hit_db.py`, `io/stamps.py`): HDF5 hit databases and stamps files now accept hit tables with pandas nullable types.
- `HitDatabase.to_dataframe(columns=...)`: keeps the rows of observations that have none of the columns asked for. Old HDF5 databases with nested groups (an `obs_id` containing `/`) are recognised again.
- `HitBrowser` and plots (`hit_browser.py`, `plotting.py`): fixed cutouts of hits at the band edge, closed the figure when a grid of hits fails to plot, and `plot_hit_summary` now works without an `snr` column.
- Stamps and cutouts with a moving bandpass (`normalize.normalize_cutout`): a cutout that reaches past its gulp is no longer cut short.
- SIGPROC files (`thirdparty/sigproc.py`): headers are read and written as little-endian, truncated or implausibly long strings raise an error, and the length of 1-bit files can be computed.
- Cadence search (`cadence_cluster.py`): hits with a non-finite frequency, time or drift rate are left out of the pre-filters and comb search, and a zero cluster birth no longer divides by zero.

### MCP server

- Queries (`read_hits`, `query_database`): accept only comparisons, arithmetic, and elementwise functions of columns. They could run arbitrary Python code before.
- `HYPERSETI_MCP_ROOTS`: now applies to every path, including presets, rule sets, catalogs, flag files, and links to files outside the allowed directories.
- `overrides` arguments: accept config options only.
- `convert_hits`: never replaces its input or a hit database, and keeps the old output if the conversion fails.
- `run_search`, `run_batch_search`, `search_cadence`: refuse existing observations before searching, and batch searches need files with distinct names.
- `find_cadence_events`, `plot_event`: treat the first letter of the pattern as ON.
- Plots: calls made at the same time no longer mix or blank their figures.
- `screen_hits`, `classify_hits`: save only to `.csv` or a hit database.
- `inspect_file`: recommends the gulp size that `find_et` would choose.
- `list_files`: skips links outside the allowed directories and reports what it could not read as `unreadable`.
- Tools that write files are marked as destructive, and searches release cached GPU memory when they finish.
- File names (`mcp_server.py`): a file in the working directory can no longer take the place of a bundled flag list, rule set or catalogue of the same name, and so bypass `HYPERSETI_MCP_ROOTS`.
- Tools (`mcp_server.py`): `plot_hit` uses the config stored in the hit database, `plot_spectrum` rejects a frequency range outside the band, `hit_index` is always the row in the stored table and is not saved to CSV, screening counts skip missing values, and `hyperseti_status` works when the GPU cannot be queried.

### Search behaviour (changes results)

- Noise of crowded gulps (`preprocess.normalize.noise_cap`, default 1.1): added a limit on the noise scale of a gulp, relative to that of its quiet parts. Interference that fills much of a gulp raised the scale by up to 3 times, which lowered the S/N of every signal in it. Clean gulps do not change. `null` restores the old behaviour.
- Blanking iterations (`hitsearch.iterative_blanking.max_iter`): raised the default from 4 to 16, as crowded gulps still gave many new hits in the fourth. Gulps that stop finding hits earlier still end early. With `noise_cap`, this recovers 77% instead of 68% of tones added to six crowded coarse channels of a GBT L-band scan, and 89% instead of 86% in six of another scan. Crowded scans give up to about twice as many hits and take longer (46 s instead of 29 s for one scan).
- Default kernel (`dedoppler.kernel`): changed from `ddsk` to `jetsum`, for all presets and for configs that do not set it. S/N changes slightly because of the `exact` smearing correction, and hits can differ where broadband interference is strong. Searches now need at least two time samples and at most 11 boxcar widths. Set `dedoppler.kernel: ddsk` for the previous behaviour.
- Smearing width (`dedoppler.smearing_width: next | nearest`): the smearing correction of the `ddsk` and `dedoppler` kernels now sums one channel more than the whole number of channels a tone drifts per integration (`next`). It used to round down, which left tones that cross 1 to 2 channels uncorrected. In simulated noise at a threshold of 7, recovery of faint tones that cross 1.4 channels per integration rose from 42% to 70%. Bright tones that cross close to a whole number of channels are reported at a lower S/N, by up to about a quarter at one channel per integration (`nearest` avoids this, but finds fewer faint tones). In bands with heavy interference the number of hits changed by −6% to +17% in tests. The old rounding is no longer available. The `jetsum` kernel is not affected.
- Noise level (`normalize` with `method: mad`, the default): fixed a small positive offset in normalized noise that gave fast drifts and wide filters too high an S/N. The level was the median, but noise power is skewed and its mean, which is what adds up along a drift path, is higher (by 0.033 standard deviations for GBT high-resolution data). S/N falls by about 0.13 for slow drifts and 0.7 at 4 Hz/s. In simulated noise, false hits at S/N 5.6 or more fell from 668 to 156, and those above 2 Hz/s from 169 to 7; with boxcars up to 128 channels, false hits fell from 889 to 147 in another set. At a fixed threshold, weak signals near it can be lost.
- Frequency-comb iterative blanking (`hitsearch.comb_blanking`, `hyperseti.comb`): detects periodic frequency combs and dense narrowband multi-carrier RFI packs sharing a Doppler drift rate during iterative blanking, harvests and blanks all member teeth in a single GPU pass, and collapses each comb into one representative hit annotated with `comb_n_teeth`, `comb_spacing_hz`, `comb_acf_r`, `comb_f_min`, `comb_f_max`, `comb_bw_hz`, `comb_tcorr`, and `comb_peak_cv` (registered in `hit_db_schema.yml`). Periodic combs use a local-neighbor lattice filter (zero phase walk, sparing off-lattice signals at the same drift rate); non-periodic time-varying dense packs use a dual steady-ETI exemption gate (`ddsk > sk_gate` or radiometer-normalized temporal template projection `z_mod > z_mod_gate`); sparse multi-tone signals (such as Voyager 1) and clean bands are unchanged (`comb_blanking: false` restores the previous per-tooth blanking).
- Default drift plan (`dedoppler.plan`): changed from `stepped` to `auto`, which means the new `hybrid` plan for the `jetsum` kernel and `stepped` for `ddsk` and `dedoppler`, whose results do not change. The `cadence` and `gbt` presets keep `optimal`. With `jetsum`, a search has nearly twice as many drift trials, so drift rates and S/N change slightly, and more fast tones are found: 97.8% instead of 95.3% of injected tones of S/N 60 at up to 4 Hz/s. Set `dedoppler.plan: stepped` for the previous trials.
- Post-search component grouping, morphology classification, and RFI source identification (`classification`, `hyperseti.classify`, `hyperseti/catalogs/`): groups cross-gulp comb segments and sparse same-drift tone sets (such as Voyager 1 carrier + ±22.5 kHz sidebands or M-FSK) into `component_id`, assigns physics-based Stokes-I morphology labels (`signal_class`: `CW_TONE`, `IMPULSIVE_NARROWBAND`, `CARRIER_SIDEBANDS`, `M_FSK`, `PRN_CDMA_COMB`, `CLOCK_COMB`, `FDMA_MULTICARRIER`, `TDMA_BURST`, `WIDEBAND_CONTINUUM`), and matches components against bundled (`satellites`, `spacecraft`) or user YAML/CSV carrier catalogs using multi-attribute physical constraints (`rfi_source`, `rfi_category`, `rfi_source_confidence`) without falsely tagging steady narrowband signals inside RFI bands.
- setigen frequencies (`hyperseti.io.setigen.from_setigen`): fixed the frequency axis to start at `frame.fs[0]` rather than `fch1` going up. With setigen's default `ascending=False`, `fch1` is the highest frequency while `frame.data` is ordered in increasing frequency, so every frequency (`f_start`, `f_end`, `f_corrected`, plot axes, and preflag ranges) was previously too high by the bandwidth less one channel. Channel `i` now matches `frame.get_frequency(i)` for either orientation; channel indices, drift rates, and S/N are unchanged.
- Exact raw power for `hit_sk` and `blk_sk` (`normalize`, `rfi.hit_features`, `rfi.block_sk`): `normalize()` now stores the per-integration baseline removed by moving bandpasses as `preprocess['time_offset']` (beam, time) in units of `scale`, so `raw = (normalized + time_offset[t]) × scale + level` holds exactly and both features use it. On Voyager, `hit_sk` changes by about 0.5% for the carrier and bright sidebands (5.68 to 5.71 for the brightest sideband) and up to about 5% for faint noise-like hits, while `blk_sk` changes by less than 0.2%; hit counts, S/N, every other column, and `gbt_seticore2` screening results are unchanged.
- Pipeline defaults (`hyperseti/config.py`): consolidated all defaults into `DEFAULT_CONFIG` (the `standard` preset), merged into every config by `merge_config()` across `find_et`, `GulpPipeline`, `findET`, survey functions, and `resolve_config()`, with other presets defined in `PRESET_CHANGES` so `None`, `{}`, and `'standard'` run identically. Enabled normalization, SK flagging of noise statistics, a moving bandpass (moving-median after the schema change), DC-spike removal when channelization is known (`dc_spike: 'auto'`), and the smearing correction by default (including in `wideband`); configs setting `poly_fit` without `bandpass` keep the polynomial bandpass. On Voyager 1, the defaults find all 5 Voyager signals with the carrier at S/N 1064 (788 without the smearing correction; about 450 false hits without bandpass flattening).
- Drift-rate grid (`dedoppler.drift_offsets()`): defined each drift path by its total shift across `(N_time - 1)` intervals, giving a drift step of `foff / ((N_time - 1) * tsamp)` (matching bliss) rather than `foff / (N_time * tsamp)`, shared across dedoppler, blanking, hit-feature, and CPU stamp code. The Voyager carrier now reports at −0.3674 Hz/s (bliss: −0.3674), and `f_end` is the frequency at the last sample centre.
- Gulp overlap and ownership (`pipeline.plan_gulps`, `auto_overlap`): gulps now stay within coarse channels, overlap inside a coarse channel by enough channels for any signal in the drift range (`n_overlap: 'auto'`), stay full size so GPU buffers allocate once, and keep each hit only in the gulp containing its drift-path midpoint so edge-crossing signals are neither lost nor duplicated.
- Edge blanking (`blanking.blank_edges`): now zeroes channels at each coarse-channel edge by absolute channel index rather than at every gulp edge, avoiding holes inside coarse channels (`mode='gulp'` restores the old behaviour).
- Boxcar trials and smearing correction (`dedoppler.apply_matched_filter`, `kernels/smear_corr.py`): now run the dedoppler once per gulp (and blanking pass) and apply each boxcar width and smearing boxcar as a single convolved CUDA filter normalized by the root sum of squared weights, keeping S/N calibrated when both are enabled and removing the 'Not sure yet' warning; DDSK is computed on the unfiltered plane.
- Moving-median bandpass (`normalize.moving_median_bandpass`): added a mask-aware moving median with linear edge extrapolation and MAD noise estimation (`preprocess.bandpass.method: moving_median`, `noise_model: mad`) as the default bandpass, replacing the moving average for better robustness to strong narrowband signals and RFI (causing small S/N changes; `bandpass.method: moving_average` restores the previous behaviour).
- Stepped plan docs: corrected the documentation to state that the `stepped` plan stops at `max_dd` rather than searching beyond it.
- Track-overlap merging (`hits.merge_hits`): a weaker hit is dropped only if it is itself wide (at least `track_overlap_min_boxcar`). Before, a narrowband signal that crossed a strong wide one was dropped too, although such signals should be kept.
- Skipping flagged gulps (`preprocess.flagging.max_flag_frac`): preflagged channels no longer count towards the flagged fraction of a gulp, so the clean part of a mostly preflagged gulp is now searched instead of skipped.
- Numeric telescope IDs (`coarse_channel.telescope_id`): `'6'` and `6.0` are now accepted, which changes `f_corrected` for files or configs that give the ID in that form.
- `--n-overlap` (`findET`): now defaults to `pipeline.n_overlap` from the config, which it used to override with `auto`.
- `off_threshold` (`run_cadence`, `find_et_cadence`): is kept when `threshold` or `set_values` is also given. Before, the OFF scans were searched at the ON threshold.
- `--set` and `set_values` (config): setting one option of a disabled step no longer switches the step on. For example, `hitsearch.iterative_blanking.padding` leaves blanking off.
- Shorthands (config): `edges: true` uses the default 32 channels (was 1), `normalize: std` selects that method, and `blank_extrema: true` needs a threshold (was 1.0).
- `--screening` (`findET`, `find_et`): keeps the `drop` setting of the config, and `--set screening.*` takes precedence over it.
- Legacy `blank_hits` (config): keeps an `n_blank` given beside it.
- `screen_hits` (`screening.py`): a missing `in_bb_segment` now counts as False instead of True.
- Comb blanking (`comb.harvest_comb_teeth`): keeps the representative hit of a comb whose hits also fall in a neighbouring drift cluster. Before, whole combs could disappear from the hit table.
- OFF-scan combs (`seticore` and `hdbscan` cadence searches): every tooth of a regularly spaced comb that comb blanking reduced to one hit now counts as an OFF hit, so signals on a comb seen in OFF scans no longer pass as events.
- Chance combs (`hdbscan` cadence search, `comb_max_chance`): a comb must now be unlikely to be a chance alignment of unrelated tracks (probability at most 0.01). Before, any three aligned tracks made a comb, so a clean signal could be vetoed as `comb_rfi`; with 100 OFF tracks within 250 kHz at its drift rate, this happened in about 30% of simulated cases and now in none of 208. Real combs of three teeth in a crowded band may no longer be recognised; `comb_max_chance=None` restores the previous behaviour.
- Carrier catalogs (`classify.identify_rfi_sources`): the tolerance for harmonics of a tone spacing is at most 10% of the spacing, so `GPS_L2C` no longer matches almost any comb.
- Drift-path spectral kurtosis with boxcars (`kernels/dedoppler.py`): the `ddsk` kernel now scales the per-integration baseline by the square root of the boxcar width, which changes `hit_sk` for widths above 1.
- Smearing widths (`dedoppler.apply_boxcar_drift`, `kernels/smear_corr.smearing_nchan`): a drift of a whole number of channels per integration is no longer rounded down by one through floating-point error.
- Signal extents with boxcars (`kernels/signal_extent.py`): fixed a read out of bounds when boxcar trials run without the smearing correction.
- `min_fdistance: auto` (`pipeline.py`): now follows the larger of `|max_dd|` and `|min_dd|`, so it grows for drift ranges that reach further below zero than above.
- Gulped searches of a sliced `DataArray` (`pipeline.search_gulps`): hits are assigned to gulps by their position within the slice, so hits are no longer lost.
- `incoherentPower` (`io.hit_writers.incoherent_power`, `.hits` output): now the mean per time-frequency pixel, like the `power` column, so values for boxcar hits are smaller by the square root of the width.
- RFI catalogues (`classify.py`): CSV catalogues may list several `subcarrier_hz` values separated by `|`, and a source without a telescope of its own keeps that of its catalogue.

### New features

- Track event search (`hyperseti.cadence.TrackEventSearch`, `method='track'`, `findET --cadence-method track`): added a cadence method for crowded bands. It matches hits on frequency along the track, drift rate and kurtosis, so a signal that crosses interference is kept, and takes about 0.1 s for 290 000 hits. In six crowded channels of an L-band cadence it finds 59% of added ON-only tones, against 13% for `seticore` and `hdbscan`. The default method is still `seticore`.
- Data check (`hyperseti.cadence.check_events`, `data_check=`, `findET --[no-]data-check`): added a step that measures each event along its path in the OFF scans' data and rejects it if it is there too. This finds interference that has no OFF hit. It is on by default for `track` only, and works with every method. Rejected events are in `CadenceResult.rejected_events` (`findET --rejected-out`).
- `jetsum` kernel (`dedoppler.kernel: jetsum`, `--kernel jetsum`, `kernels/jetsum_search.py`): added a search over all drift rates and boxcar widths together, with the smearing correction included, using the ESAM algorithm. On simulated gulps of 2^20 channels it takes about as long as `ddsk` with one or two boxcar widths, 40% as long with 6 and a ninth as long with 10, and needs a quarter to a third of the GPU memory. `dedoppler.jetsum.smearing` selects the `exact` correction or a `boxcar` of the channels crossed per integration, rounded down, and `dedoppler.jetsum.planner` sets the planning effort. It is the default kernel.
- Speed and GPU memory of searches (`hits.py`, `comb.py`, `pipeline.py`): results are unchanged, checked on Voyager and on two L-band gulps with strong interference. `merge_hits` compares hits in blocks and is 6 to 14 times faster on those gulps, hit features are computed once per search instead of once per boxcar width, and comb blanking transforms a few rows at a time. With 6 boxcar widths, the L-band gulps take a third less time with `ddsk`, and their peak memory falls from 4.4 to 1.9 GiB in the worst case.
- `hybrid` drift plan (`dedoppler.plan: hybrid`, `--plan hybrid`, `dedoppler.plan_hybrid`): added a plan whose step doubles with the drift rate. With the `jetsum` kernel and `exact` smearing, fast drift trials share most of their sums: a search of 2^20 channels up to 10 Hz/s takes 21 ms instead of 32 ms with one boxcar width, and 36 ms instead of 41 ms with 6. Sharing needs a jetsum newer than 0.5.0. An older one still works but is slower, and a warning says so.
- `benchmarks/search_kernels.py`: added a benchmark of the search time and GPU memory of each kernel.
- `dedoppler(trials=...)`: added an option to compute only some drift trials. `harvest_comb_teeth` passes the trials that it needs to `make_planes`.
- Schema-validated config (`hyperseti/config_schema.yml`): added stage-grouped schema validation (`preprocess`, `dedoppler`, `hitsearch`, `pipeline`, `screening`, `output`), shorthand expansion (`bandpass: moving_average`, `sk_flag: true`), legacy flat-key migration (`bandpass_n_points`, `noise`, `blank_hits`, ...) with `DeprecationWarning`, and combined `ValueError` reporting for unknown keys, wrong types, and out-of-range values.
- `hyperseti_check_config`: added a CLI tool that validates a YAML config or preset with optional overrides, prints the resolved config (`--changed-only`, `--yaml`), and exits with status 1 on invalid configs.
- Agent support (`AGENTS.md`, `CLAUDE.md`, `skills/hyperseti/`, `hyperseti/mcp_server.py`): added coding-agent instructions, an Agent Skill (`SKILL.md` plus config and hit-table references), and the `hyperseti-mcp` MCP server (with the `mcp` extra and pixi environment) exposing GPU status, file inspection, config validation with warnings (`get_config`), search and cadence tools (`run_search`, `search_cadence` with `set_values`), hit reading, screening, conversion, PNG plotting, and schema/preset/column resources, restricted to directories in `HYPERSETI_MCP_ROOTS` and refusing non-hitdb output paths.
- Parallel and multi-file searches (`hyperseti/pipeline.py`, `hyperseti/survey.py`): added background gulp prefetching (`find_et(..., prefetch=True)`), multi-GPU single-file splitting (`gpu_id=[0, 1]`), and the `hyperseti.survey` module (`find_et_batch()`, `iter_find_et()`, and `run_cadence()`).
- `findET` CLI: added multi-file input into one hit database, end-to-end cadence search (`--cadence ABACAD`, `--cadence-method`, `--off-threshold`, `--events-out`), `--output-type`, `--n-overlap`, `--screening`, multi-GPU lists (`-g 0,1`), `--out-dir`, and search overrides (`--max-dd`, `--threshold`, `--kernel`, ...). Made config files optional, changed the default output from `./hits.csv` to `<input>.hitdb`, and had `findET.run()` return results for scripting while the console entry point exits with status 0.
- Appending hit databases (`find_et`): now opens hit databases in append mode, storing each search under its `obs_id` (defaulting to the file basename) and replacing only that observation (`overwrite_obs=False` raises instead).
- Barycentric `.dat` frequencies (`hyperseti/barycentric.py`): added offline astropy barycentric correction with built-in telescope locations so `Corrected_Frequency` is barycentric (disabled with `--no-barycentric` or `config['output']['barycentric']`) and `freq_start`/`freq_end` span the signal's drift path plus extent; updated `tsdat` to share the writer without needing blimpy.
- Stamps (`hyperseti/io/stamps.py`): added `write_stamps()` and `read_stamps()` to store per-hit cutouts (raw or S/N-normalized) in HDF5, exposed via `HitBrowser.to_stamps()`, `hsconvert --to stamps`, and `*.stamps.h5` outputs from `find_et` (unlike seticore `.stamps`, which hold raw voltages unavailable from filterbank input).
- Injection-recovery and sensitivity (`hyperseti/injection.py`): added `make_background`, `inject_signals`, `injection_recovery`, `recovery_summary`, `plot_recovery`, `min_flux_density`, `min_eirp`, and `sensitivity` (Enriquez et al. 2017).
- Multi-beam support (`hit_writers.incoherent_power`, `hyperseti/screening.py`): computed `incoherentPower` in `.hits` output as the incoherent beam sum along the drift path, added `multibeam:` screening rules (`multibeam` and `beam_contrast` flags plus a bundled `multibeam` rule set), and allowed combining rule sets as a list.
- Moving-bandpass cutouts (`HitBrowser.extract_hit()`, `view_hit()`): hits now record the moving-average or moving-median window and per-gulp centre and spread so cutouts re-normalize consistently with the search.

### Performance and internals

- Unfinished gulps (`pipeline.search_gulps`): logs a warning with the number of gulps that still gave new hits in the last blanking iteration.
- Comb blanking (`comb.harvest_comb_teeth`): skips the comb analysis once `max_blank_frac` of a gulp is blanked, when no comb can be blanked any more. Hits do not change.
- Component grouping (`classify.group_components`): replaced Python loops with array operations, about 7 times faster for 25,000 hits. Components do not change.
- Start-up (`hyperseti/__init__.py`): switched public names to lazy loading and deferred imports of scikit-learn, matplotlib.pyplot, and astropy.coordinates, cutting `import hyperseti` from 2.5 s to about 1 s and a Voyager `findET` comparison run from 6.9 s to about 3 s.
- Boxcar memory (`hyperseti/dedoppler.py`): eliminated extra dedoppler-plane-sized buffers for additional boxcar widths.
- Base classes and pure filters (`KernelManager`, `EventSearch`, `hyperseti.filter`): turned `KernelManager` (`grid`, `block`, `nbytes`, `free()`) and `EventSearch` (`EventSearch.empty_events()`) into documented abstract base classes, exposed `boxcar_filter`, `boxcar_smear_sumsq`, and `matched_filter_norm` as pure array functions, and made `apply_boxcar` raise `ValueError` for an unknown mode.
- `find_et_cadence`: now accepts configs without a `hitsearch` section.

### Plotting and visualization

- Pixel centres and extents (`hyperseti/plotting.py`): centred image pixels on their channel, frequency, or drift-rate values (channel extents now start at `c0 - 0.5`), fixing the half-pixel offset that placed overlaid hits on pixel edges.
- `overlay_hits()` (`hyperseti/plotting.py`): preserved axis limits (`keep_limits=True`), mapped hit drift rates onto the plotted `driftidx` grid rather than the pipeline's `driftrate_idx`, computed waterfall drift paths from the plotted observation length instead of `f_end`, drew all drift paths as a single artist for speed, and raised a clear error when required plot metadata is missing instead of silently drawing MHz on a Hz axis.
- `plot_event()` (`hyperseti/plotting.py`): used the event frequency as a common reference across panels so `sharex` aligns scans with different `fch1`, displayed a note when a scan misses the event window, overlaid the highest-S/N matched hit per scan, and copied file-backed cutouts before closing files.
- `view_hit()` (`hyperseti/hit_browser.py`): widened the dedoppler stamp by the maximum drift before cropping back to the waterfall channels to align dual panels without edge artefacts, called `tight_layout()` only on figures it creates, and validated the `ax` tuple in dual mode.
- Plotting validation and arguments (`hyperseti/plotting.py`): raised `ValueError` (was `RuntimeError`) for bad `plot=` values, raised clear errors for incompatible axis/data combinations (e.g. `time_elapsed` on a dedoppler array) and out-of-range `beam_id`, made `imshow_*` arguments after `yaxis` keyword-only, and replaced `apply_transform` with `transform=` (keeping `apply_transform=` as an alias).
- `PlotAxes` (`hyperseti/plotting.py`): added a shared coordinate model stored on each axes to convert between channels, frequencies, drift rates, and times.
- New plotting options and helpers (`hyperseti/plotting.py`, `hyperseti/hit_browser.py`): added `fbin=` (int or `'auto'`) and `fbin_func=` (`'max'` default), `f_ref=`, `show_spectrum=True`, `colorbar_label=`, `title=`, `plot_spectrum()`, `plot_hits()` / `HitBrowser.plot_hits()`, `overlay_hits()` options (`color_by=`, `annotate=`, `show_extent=`, on by default in `view_hit`), `plot_event()` options (`share_clim=True` and event title), and `HitBrowser.view_hits(plot='dual')`.
- High-level cadence, diagnostics, and docs (`hyperseti/cadence.py`, `hyperseti/plotting.py`, `docs/tutorials/`): added `CadenceResult` from `find_et_cadence` (with `.summary()`, `.find_events()`, `.label_hits()`, `.view_event()`, `.plot_hits()`, `.browse_scan()`, `.to_db()`, and tuple unpacking `(events, scans)`), `DataArray.sel_freq()`, `default_config()` / `resolve_config()` / `CONFIG_PRESETS`, diagnostics helpers (`plot_hit_summary`, `plot_screening_summary`, `plot_cadence_diagnostics`, `plot_waterfall_and_dedopp`, `HitBrowser.screen()` / `summary()` / `plot_summary()` / `plot_hits()` / `view_hit(plot='triple', overlay_nearby=True)`), Google-style docstrings and type annotations, and three Voyager 1 tutorials (`docs/tutorials/`).

### Refactoring and code cleanup

- Configuration loading (`hyperseti/config.py`): consolidated preset resolution and override handling (keeping `io/load_config.py` as a compatibility shim), fixed `n_blank <= 1` (`blank_hits=None`) and `poly_fit > 0` override handling, and fixed empty or non-dict YAML handling in `load_config()`.
- Shared helpers and lazy imports (`hyperseti/gpu.py`, `hyperseti/log.py`, `hyperseti/io/`): added shared array, CUDA, and uniform-filter helpers, added case-insensitive lazy level tracking, and pre-bound `load_data` and `load_config` on `hyperseti.io` to prevent PEP 562 submodule shadowing.
- Data model and shared utilities (`hyperseti/data_array.py`, `hyperseti/dimension_scale.py`, `hyperseti/io/`): fixed `DataArray` metadata round-tripping (`TimeScale.time_start`, `units`, `slice_info`, `parent_shape`), `sel_freq` descending `foff` symmetry, `DimensionScale` unit adoption and arithmetic, `coarse_channel` `nfpc` precedence, and single-open `filterbank` header parsing; extracted shared `normalize_cutout`, `format_dat_row`, `dedoppler_cpu`, and `SignalExtentMan`.
- Screening and cadence internals (`hyperseti/screening.py`, `hyperseti/cadence_cluster.py`, `hyperseti/cadence.py`): hardened `screening.py` (`PathLike` rules, negative `beam_idx` in `multibeam_coincidence`, unknown-key warnings, scoped multibeam application), refactored `cadence_cluster.py` shared helpers, non-finite kinematics filtering, and post-claim `max_gap` re-split, and simplified `cadence.py` (`Scan.resolve_path`, lazy clustering imports, unified `EventSearch.empty_events`, `CadenceResult` fixes).
- Plotting and browser internals (`hyperseti/plotting.py`, `hyperseti/hit_browser.py`): updated `apply_transform` in `plot_event` `share_clim`, OFF-beam inheritance, `plot_cadence_diagnostics` validation, empty summary titles, aligned `plot_waterfall_and_dedopp`, `extract_hit` `attrs['preprocess']` and `S/N` units, sliced `DataArray` channel windows via `gulp_channel_offset`, and lazy plotting imports.
- Documentation refresh (`docs/`): updated the Sphinx API reference, usage and pipeline guides, packaging metadata, tutorial notebooks, and `try_hyperseti.ipynb`.

### CPU-only installation and non-GPU support

- Optional CuPy (`pyproject.toml`): made `cupy` optional and added extras (`gpu`, `cuda12`, `cuda13`, `cuda11`, `capnp`) so `hyperseti` installs and imports on CPU-only machines (e.g. laptops, macOS, login nodes).
- GPU abstraction (`hyperseti.gpu`): decoupled top-level `cupy` imports with `HAS_CUPY`, `require_cupy`, `is_cupy_array`, `to_numpy`, and `as_gpu`, raising an actionable `ImportError` when GPU-only entry points (`find_et`, `GulpPipeline`, `hitsearch`, `findET`) run without CuPy.
- CPU signal processing (`hyperseti/normalize.py`, `hyperseti/filter.py`): added native NumPy/SciPy support for `normalize()`, `moving_average_bandpass()`, and `apply_boxcar()` alongside GPU arrays.
- Deferred kernel imports (`pipeline.py`, `findET.py`): deferred GPU kernel imports so `hyperseti.pipeline`, `hyperseti.findET`, `findET --help`, and `findET --version` work without CuPy.
- Top-level CPU API (`hyperseti/__init__.py`): re-exported `DataArray`, `from_metadata`, `split_metadata`, `load_data`, `from_h5`, `from_fil`, `HitDatabase`, `HitBrowser`, `imshow_waterfall`, `imshow_dedopp`, `overlay_hits`, `plot_event`, `screen_hits`, `describe_flags`, `find_events`, and `find_et_cadence`.
- `hyperseti.convert.load_hit_table()`: now closes `HitDatabase` handles with a context manager.

### HitBrowser, HitDatabase, and plotting

- `HitBrowser` (`hyperseti/hit_browser.py`): added `filter()`, `query()`, `sort_values()`, `head()`, `view_hits()` contact sheets, `interact()` notebook widget, `to_csv()`, `to_dat()`, `to_hits()`, context-manager support (`with ...` / `close()`), `_repr_html_()`, and pure-CPU `_dedoppler_stamp_cpu()` so `view_hit(..., plot='dedoppler'|'ddsk'|'dual')` works without a GPU. Fixed drift-padding unit scaling (`drift_rate * t_elapsed / f_step`), band-edge clamping, multi-beam `b{beam_idx}_` lookup in `extract_hit()`, and signed drift step resolution (`abs(delta_dd)`), and changed `to_db()` defaults to `mode='a', overwrite=False` to avoid overwriting multi-observation databases.
- `HitDatabase` (`hyperseti/io/hit_db.py`, `hit_db_schema.yml`): added `mode='a'` append support, `add_obs(..., overwrite=False)`, `remove_obs()`, `summary()`, `to_dataframe()`, `query()`, `browse_obs(data_dir=...)` relocation fallback, context-manager/len/contains/getitem/repr helpers, `lzf` HDF5 compression, and optional `getpass.getuser()` (`include_user=True`) and `created_at` metadata. Fixed schema units for `frequency_step` / `driftrate_step` (`Hz` / `Hz/s`) and `^b(\d+)_(\w+)$` regex pattern matching.
- Plotting (`hyperseti/plotting.py`): changed figure-creating functions (`imshow_waterfall`, `imshow_dedopp`) to return `(fig, ax)` and accept `ax=`, `percentile=`, and `log=` (while `overlay_hits` returns `ax` and still registers `plt.sci(im)`), replaced `imshow` with `pcolormesh` for non-uniform (`stepped`) drift-rate axes, fixed sub-2 Hz floating-point extent calculation in `_get_extent()`, updated `overlay_hits()` to plot drift trajectories (`t` vs `f(t)`) on waterfalls and markers on dedoppler plots, and added `plot_event()`.

### Cadence event search and hit screening

- HDBSCAN cadence search (`hyperseti/cadence.py`, `hyperseti/cadence_cluster.py`): added `HDBSCANEventSearch` (`method='hdbscan'`) and `label_hits()`, combining $O(N \log N)$ pre-filtering (`prefilter_candidates`), midpoint-frequency and SK/property HDBSCAN track clustering, drifting and static frequency comb detection, and non-local property clustering.
- `SeticoreEventSearch` and cadence runner (`hyperseti/cadence.py`): upgraded `SeticoreEventSearch` with NumPy/searchsorted indexing (preserving integer hit column dtypes), multi-beam isolation (`beam_idx`), drift-interval overlap checking in Step 3 (`count_overlap`), optional `max_drift_diff`, empty-`scans` guards, and typed empty DataFrames. Fixed `find_et_cadence()` to close each `HitBrowser` via `try...finally` and reject a single `filename_out` across multi-scan cadences.
- Hit screening (`hyperseti/screening.py`): vectorized per-hit parameter arrays with typed `float64`/`bool` arrays instead of `dtype=object`, added `reject_nan: bool = True` (fail-closed handling for `NaN` in `blk_sk`, `hit_sk`, `flag_frac`), safe `telescope_id` parsing (`NaN`/floats/names), single-sided `zero_drift_low`/`zero_drift_high` boundary fixes so `drift_rate == 0.0` is vetoed, and `zero_drift_tol: None` fallback.

### CUDA kernels, signal processing, and pipeline

- CUDA kernels and blankers (`hyperseti/kernels/`, `hyperseti/blanking.py`, `hyperseti/utils.py`): fixed `KernelManager.info()` and removed global `mempool.free_all_blocks()` from `KernelManager.__del__()`; replaced 2-pass NMS in `peak_finder.py` with single-pass `filterAdjacentKernel`, `NaN` propagation guards, and workspace `keep_mask_gpu`; parallelized and shared-memory-tiled `smear_corr.py` with `cp.empty` workspace reuse; added `D_TILE=4` register tiling and `n_valid`/`S1 == 0` SK guards in `kernels/dedoppler.py`; fixed `blank_hits.py` and `blanking.py` (64-bit shift arithmetic, inclusive clamped edge padding, empty DataFrame guards, CPU `blank_hit` bounds checks, and `blank_hits()` MHz/Hz `Quantity` conversion); and updated `@timeme` in `utils.py` to use `perf_counter()` with CUDA stream synchronization and `functools.wraps`.
- Signal processing and pipeline (`hyperseti/kurtosis.py`, `hyperseti/normalize.py`, `hyperseti/dedoppler.py`, `hyperseti/hits.py`, `hyperseti/rfi.py`, `hyperseti/pipeline.py`, `hyperseti/findET.py`): unified `rfi.n_accumulations` (`max(1, round(2 * tsamp * |df|))`); fixed `kurtosis.py` (`float64` accumulation, Nita & Gary 2010 generalized SK variance, GPU thread race, 2D beam padding); stabilized polynomial bandpass fitting on rescaled `[-1, 1]` coordinates and added 2D mask support and in-place `nan_to_num` in `normalize.py`; fixed `dedoppler.py` (`uniform_filter1d` import, narrow `[min_dd, max_dd]` bounds, avoided `preprocess` deepcopy, signed `dedoppler_simple` shifts); replaced per-hit GPU sync loops in `hits.py` with `signalExtentKernel` and fixed `threshold < 5`, MHz extent units, slice origin (`fs.start is None`), and optional `use_physical_drift` in `merge_hits()`; fixed `block_sk` (`posinf`/`neginf`) and batched `hit_features` with `blank_mask` support in `rfi.py`; fixed `GulpPipeline` / `find_et` (`mm_sc` pass-through, `blank_hits: False`, scalar blanking options, skip final blanking, `n_overlap` dedup, 0-hit screening, `log_output` path/cleanup); and added a missing `--config` check in `findET.py`.

### Core data model, security, and packaging

- Data model (`hyperseti/dimension_scale.py`, `hyperseti/data_array.py`): fixed `DimensionScale`, `TimeScale`, `ArrayBasedDimensionScale`, and `DataArray` slicing, indexing, nested `sel()`, `iterate_through_data()` edge cases, `attrs` isolation, `beam_id` step (`1`), and resource `close()` cleanup.
- I/O and security (`hyperseti/io/`, `hyperseti/tsdat.py`, `hyperseti/log.py`): added `os.PathLike` support in I/O loaders, switched config and schema YAML loaders to `yaml.safe_load`, fixed `write_dat` and `write_hits_capnp` file handle leaks and partial coarse-channel clamping, fixed `tsdat.py` (`foff * 1e6`), fixed `log.py` mutable defaults, and fixed `test_data/__init__.py` `fch1`.
- Minimum Python and dependency floors (`pyproject.toml`, `docs/requirements.txt`, `requirements.yaml`): raised minimum Python to `>=3.11` and updated dependency floors to resolve all 72 GitHub Dependabot alerts; removed obsolete `hyperfrost`, `codecov`, `pytest-runner`, and `pytest-codecov` references.
