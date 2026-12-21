# Changelog

All notable changes to `hyperseti` are documented in this file.

## [2.0.0] (unreleased)

### Flagging methods, preflag lists and rest frames
None of these changes the default search: with the default config, hit tables are identical to before
apart from the new `f_corrected` column (checked on Voyager and setigen data for every preset and moved key).

- **IQRM and SumThreshold flagging** (`preprocess.flagging.method: iqrm | sumthreshold`, or in a list with
  `sk`). `iqrm` (Morello et al. 2022) is a locally adaptive outlier test on a per-channel statistic
  (`statistic: sk`, log2 SK tested in both tails, or `cv`), ported step for step from the reference `iqrm`
  package with the vote counting vectorised for CuPy; tests check it gives the same mask. `sumthreshold`
  (Offringa et al. 2010) runs on the residual from a moving-median bandpass, one CUDA kernel per window
  size (`hyperseti/kernels/sumthreshold.py`; NumPy on CPU), and flags channels with more than
  `max_frac_chan` of their samples flagged; `axes: frequency` (default), `time` or `both`. On the Voyager
  file (1 048 576 channels) IQRM flags 2.1% of channels (`sk`) or 1.1% (`cv`), close to its 0.7%-per-run
  rate on pure noise, and SumThreshold 309 channels; each takes about 0.1–0.2 s on the GPU.
  `hyperseti_check_config` warns about `[sk, iqrm]` on SK and about SumThreshold along time. `sk` and
  `iqrm` are skipped for single spectra (`flagging.NEEDS_TIME_STEPS`).
- **Preflag ranges and flag files** (`preprocess.preflag.ranges`, `preprocess.preflag.file`; new
  `hyperseti.preflag` module): known-bad bands, inline (`[{f_lo, f_hi, name}]`, MHz) or from YAML / CSV
  flag files, are flagged like the coarse-channel edges: left out of the statistics and zeroed. The bundled
  `gbt_known_rfi` list holds the four bands seticore2 rejects outright (the `reject: true` regions of
  `gbt_seticore2`). Ranges are validated in the config (`f_lo <= f_hi`, known keys); list options in the
  schema can now declare `items`.
- **`f_corrected` hit column and `--rest-frame`**: `find_et` adds `f_corrected`, `f_start` in
  `output.rest_frame` (barycentric by default, at the observation midpoint), and records the frame and
  v_corr in `hits.attrs` and in the hit database. When the correction cannot be computed (no source
  position, as for setigen data) `f_corrected` equals `f_start` and the frame is recorded as topocentric.
  `.dat` `Corrected_Frequency` reuses the column. `tsdat`, `hsconvert` and `findET` take `--rest-frame
  barycentric|topocentric` (alias `--restframe`; `--no-barycentric` still works), and `write_dat`,
  `convert`, `HitBrowser.to_dat` take `rest_frame=`. New `barycentric.REST_FRAMES`,
  `rest_frame_velocity`, `rest_frame_frequency` and `add_rest_frame`. A geocentric frame is not planned.
- **LSRK rest frame** (`output.rest_frame: lsrk`, `--rest-frame lsrk`): frequencies in the kinematic local
  standard of rest, as astropy's `LSRK` frame defines it (the barycentre moves at 20 km/s towards RA 18h,
  Dec +30 deg, B1900). The barycentric and LSRK Doppler factors are multiplied rather than the velocities
  added: for Voyager (barycentric v_corr -14.689 km/s, LSRK offset +18.644 km/s) adding them would shift
  frequencies by 25 Hz, about 9 channels. New `barycentric.lsrk_offset_velocity`.

### Configuration (schema v2)
The config layout now follows the pipeline: sections and the steps inside them are listed in the order
they run, every optional step has `enabled`, and a step with alternative algorithms has a `method` key and
one options block per method. Search results do not change: a golden test
(`test/test_config_v2_pipeline.py`) checks that old and new configs give identical hit tables on Voyager
and setigen data, and every config and preset was checked the same way against the code before the change.
Every older key still works, with one `DeprecationWarning` that names the new key; configs stored in hit
databases are converted when read.

- **New layout** (phase 2):
  - `pipeline` first, then `observation`, `preprocess`, `dedoppler`, `hitsearch`, `screening`, `output`.
  - **`observation`** (new): `telescope` and `nfpc`, replacing `output.telescope`, `screening.telescope`,
    `preprocess.dc_spike.nfpc` and `preprocess.blank_edges.nfpc`. Old copies that disagree raise an error.
    A value set here now also sets the gulp layout (it was only used by DC spike removal and edge blanking).
  - **`preprocess`**, in run order: `preflag` (with `edges`, was `blank_edges`), `dc_spike`, `flagging`
    (was `sk_flag`), `normalize`, `blank_extrema`, `block_sk`.
  - **`preprocess.flagging`**: `enabled`, `method` (`sk`, or a list whose flags are combined), `padding`
    (was `pad_mask: true`, now any number of channels), `action` (`mask`), and the SK thresholds in an
    `sk` block. `n_sigma` is an input shorthand for both thresholds. New `hyperseti.flagging` package
    with the method registry (`FLAGGING_METHODS`) and `pad_flags()`.
  - **`preprocess.normalize`**: `enabled` (was the `normalize` bool, still accepted as a shorthand),
    `method` (was `noise_model`), and `bandpass` (was `preprocess.bandpass`) with `enabled`, `method` and
    one block per method: `moving_median: {n_points, window_size}`, `moving_average: {n_points,
    window_size, n_iter, clip_sigma}`, `poly: {order}`. `bandpass.method: null` becomes `enabled: false`,
    or `method: poly` when `poly_order` was above 0 (it fitted a polynomial then).
  - **`hitsearch`**: `merge_duplicates` (was `pipeline.merge_boxcar_trials`), `boxcar_search: {enabled,
    n_trials}` (was `pipeline.n_boxcar`; off by default, and mostly superseded by
    `dedoppler.apply_smearing_corr`), and `iterative_blanking` (was under `pipeline`).
  - **`output`**: `rest_frame: barycentric | topocentric` (was `barycentric: true | false`),
    `stamps.enabled` (new: also write `<output stem>.stamps.h5` with any output type), and
    `hit_database.overwrite_obs` (new; `find_et`, `find_et_batch`, `run_cadence` and `findET
    --no-overwrite-obs` use it when not given explicitly).
  - Presets: `wideband` is `hitsearch.boxcar_search: {enabled: true, n_trials: 10}`.
- **`GulpPipeline.preprocess()`** calls one method per step (`_preflag`, `_dc_spike`, `_flag`,
  `_normalize`, `_blank_extrema`, `_block_sk`), each reading only its own config node.
- **Flat overrides** keep their names (`n_boxcar`, `noise_model`, `sk_flag`, `blank_edges`, `bandpass`,
  `poly_fit`, ...) and set the new keys; new ones are `rest_frame`, `telescope`, `nfpc`, `flagging`,
  `normalize`, `boxcar_search`, `iterative_blanking`, `stamps` and `merge_duplicates`.
- **Warnings**: a disabled step with changed options is reported (for example `boxcar_search.n_trials` with
  `enabled: false`), and a 1.x key moved twice warns once.
- `examples/parkes_uwl.yaml` and the bundled Voyager test config use the new layout.

The rest of this section is phase 1: new machinery, with the old layout.
- **`auto` for derived values**: options worked out from the data or the file header are now `'auto'` instead of
  `null`: `dc_spike.nfpc`, `dc_spike.dc_bin`, `bandpass.window_size`, `blank_edges.nfpc`, `dedoppler.min_dd`,
  `hitsearch.min_fdistance`, `screening.telescope` and `output.telescope` (joining `gulp_size`, `n_overlap` and
  `dc_spike.enabled`). `null` is still accepted for them as an input alias. `null` elsewhere means "none".
  Code reading a config directly should test with `hyperseti.config.is_auto()` / `none_if_auto()`.
- **Schema version 2** (`config_schema.yml`): `auto` is a field type; a step can list per-algorithm option blocks
  under `methods:`, selected by its `method` key (a name or a list). The validator, `schema_defaults()`,
  `schema_node()`, the renderer and the warnings understand them (no step uses them yet).
- **Migrations** (`migrate_config()`, was `_normalize_config_input`): table-driven (`LEGACY_MOVES`, `SHORTHANDS`)
  with the same results as before. Configs stored in hit databases by older versions are migrated when read
  (`HitDatabase.get_obs_config()`).
- **`--set KEY=VALUE`** on `findET` and `hyperseti_check_config`, and `set_values=` on `find_et()` /
  `resolve_config()`: set any option by dotted key. Legacy keys and shorthands work there too.
- **No-op warnings** (`config_warnings()`): settings that have no effect (an option the chosen bandpass method does
  not use, preprocessing options with `normalize: false`, screening rules that need `block_sk` or the `ddsk`
  kernel while they are off, a changed but unused method block). `hyperseti_check_config` shows them and
  `find_et` logs them.
- **`hyperseti_check_config`**: a `flow:` line summarising the steps that will run; disabled steps fold to
  `enabled: false` plus their changed options, and unused method blocks to one line (`--all` shows everything);
  `--explain KEY` describes an option or step, with the presets that change it; `--template` prints a commented
  starter config that round-trips.
- `dedoppler()` / `dedoppler_cpu()` accept `min_dd='auto'`.
- `test_find_et` no longer passes `preprocess.n_poly`, a key the pipeline never read and the schema rejects.

### Hit databases: Parquet
- **New hit databases are Parquet** (`hyperseti/io/hit_db.py`): a directory with a manifest (`_hitdb.yaml`)
  and one Parquet file per observation, Hive-partitioned as `obs_id=<URI-encoded obs_id>/hits.parquet`, so
  pandas, pyarrow, DuckDB, Polars or R can read a whole survey with `obs_id` as a column. Columns keep the
  schema dtypes and carry their description and units as Arrow field metadata; provenance and the pipeline
  config are footer metadata (`hyperseti.<name>`). Files are written under a temporary name and renamed, so
  readers never see a partial observation. In a synthetic benchmark (32 columns), reading or querying every
  hit was about 10x faster (2000 observations x 200 hits: 1.5 s instead of 15 s). The database was smaller
  with many small observations (104 MB instead of 244 MB), but about 20% larger with 200 observations x
  20000 hits of random values, which compress poorly.
- **HDF5 databases still work**: an existing HDF5 database is opened in its own layout, and a new one is
  HDF5 if its name ends in `.h5` / `.hdf5` or with `HitDatabase(..., format='hdf5')`. `db.format` says which;
  `db.h5` is `None` for Parquet. `hyperseti_convert_hitdb` / `convert_hit_database()` convert between them,
  keeping all metadata.
- **Breaking**: `findET -o survey.hitdb` and `find_et(..., filename_out='x.hitdb')` now create a directory.
  `add_obs(compression=...)` defaults to `'auto'` (`zstd` for Parquet, `lzf` for HDF5). `HitDatabase` gains
  `mode='x'`, `format=`, `get_obs(..., columns=)` and `to_dataframe(..., columns=)`; `to_dataframe` fills
  columns that only some observations have with nulls.
- `pyarrow>=14` is now a dependency.

### Packaging and CI
- **Packaging**: `pyproject.toml` uses standard PEP 621 `[project]` metadata with the `hatchling` build backend instead of Poetry. Development dependencies are PEP 735 dependency groups (`test`, `docs`, `dev`), and the CUDA extras (`cuda11`, `cuda12`, `cuda13`, `gpu`) and `capnp` are unchanged, so `pip install hyperseti[cuda12]` still works.
- **uv and pixi**: `uv sync` / `uv run pytest` and `pixi run test` / `pixi run -e gpu test` / `pixi run -e docs docs` work from a clone; `uv.lock` and `pixi.lock` pin the environments. The pixi `gpu` environment brings CuPy and the CUDA 12 libraries from conda-forge.
- **CI** (`.github/workflows`): CPU tests on Python 3.11 to 3.13 with uv (`test/conftest.py` skips the GPU-only modules when CuPy is missing), the full suite on the self-hosted `nvidia-gpu` runner with pixi, a docs build, PyPI publishing on GitHub releases (trusted publishing), and a Docker image build. Replaces the old `pytest-cov.yml` (Python 3.7 to 3.9, missing files) and `test_push.yml`. Dependabot keeps the actions up to date.
- **Docker**: the image is based on `nvidia/cuda:12.6.3-runtime-ubuntu24.04` and installs hyperseti from `uv.lock`, replacing the CuPy 9 image that installed turbo_seti files.
- Read the Docs installs the `docs` group from `uv.lock` (`docs/requirements.txt` removed); the conda recipe reads the `[project]` table; coverage settings moved from `.coveragerc` into `pyproject.toml`.

### Fixes
- **Hit database privacy**: hit databases no longer record the username, host name or working directory (`add_obs(..., include_user=True)` / `generate_metadata(include_user=True)` restore them). `add_obs(..., store_path=False)` leaves out the input file's directory too.
- `HitDatabase.browse_obs()` tries the stored input directory when the file is not in `data_dir`.
- `HitBrowser.view_hit(overlay_nearby=True)` found no nearby hits when the frequency axis was in Hz (setigen and injected data): it compared MHz with Hz.
- `DataArray.metadata` / `from_metadata()` now round-trip unevenly spaced scales such as the stepped-plan drift-rate axis (previously rebuilt as all zeros).
- `None` overrides: `resolve_config(..., screening=None)` and `find_et(..., screening=None)` turn screening off, and `min_dd=None` / `min_fdistance=None` / `bandpass=None` clear the setting, instead of being ignored. `find_et` passes any other keyword to the config as an override (e.g. `min_dd`, `kernel`) and raises `ValueError` for unknown ones, instead of ignoring them.
- `normalize()` raises `ValueError` for an unknown `noise` estimator with every bandpass method.
- The CPU `blank_hit()` follows the same drift path as the GPU blanking and dedoppler kernels (`drift_offsets`), instead of truncating the offset each time step.
- Removed the unused `filter_adjacent_kernel` from `kernels/peak_finder.py`.

### Search behaviour (changes results)
- **setigen frequencies** (`hyperseti.io.setigen.from_setigen`): setigen keeps `frame.data` in increasing
  frequency order, and with its default `ascending=False`, `fch1` is the *highest* frequency. hyperseti
  started the axis at `fch1` going up, so every frequency of a setigen frame (`f_start`, `f_end`,
  `f_corrected`, plot axes, preflag ranges) was too high by the bandwidth less one channel. The axis now
  starts at `frame.fs[0]`, so channel `i` has setigen's `frame.get_frequency(i)` for either orientation.
  Channel indices, drift rates and S/N are unchanged.
- **`hit_sk` and `blk_sk` use the exact raw power** (`normalize`, `rfi.hit_features`, `rfi.block_sk`): the
  moving bandpasses also remove a per-integration baseline, which the stored `level` and `scale` left out, so
  `raw = normalized × scale + level` did not hold and the raw power these features rebuild was slightly off.
  `normalize()` now stores it as `preprocess['time_offset']` (beam, time), in units of `scale`, so that
  `raw = (normalized + time_offset[t]) × scale + level` exactly, and both features use it. On Voyager, `hit_sk`
  of the carrier and bright sidebands changes by about 0.5% (5.68 to 5.71 for the brightest sideband) and of
  faint noise-like hits by up to about 5%; `blk_sk` by less than 0.2%. Hit counts, S/N and every other column
  are unchanged, and no hit changes its `gbt_seticore2` screening result.
- **Defaults** (`hyperseti/config.py`, new): every option now has one default in `DEFAULT_CONFIG`, which is the `standard` preset, merged into every config by `merge_config()` (used by `find_et`, `GulpPipeline`, `findET`, the survey functions and `resolve_config()`). The other presets are defined as changes to it (`PRESET_CHANGES`), so `None`, `{}` and `'standard'` give the same search. The `wideband` preset now keeps the smearing correction on, since it combines correctly with boxcar trials. Normalisation, SK flagging of the noise statistics, a moving bandpass (moving-median since the schema change below), DC-spike removal when the channelisation is known (`dc_spike: 'auto'`) and the smearing correction are now on by default; set a key to `False` to turn a step off. Configs that set `poly_fit` without a `bandpass` keep the polynomial bandpass. On Voyager 1 the defaults find all 5 Voyager signals with the carrier at S/N 1064 (788 without the smearing correction; ~450 false hits without bandpass flattening).
- **Drift-rate grid**: a drift path is now defined by its total shift between the first and last samples, `(N_time - 1)` intervals apart, so the drift step is `foff / ((N_time - 1) * tsamp)` (as in bliss) instead of `foff / (N_time * tsamp)`. One helper, `dedoppler.drift_offsets()`, defines the path for the dedoppler, blanking, hit-feature and CPU stamp code. The Voyager carrier is reported at -0.3674 Hz/s (bliss: -0.3674). `f_end` is now the frequency at the last sample centre.
- **Gulp overlap and ownership** (`pipeline.plan_gulps`, `auto_overlap`): gulps never straddle a coarse channel, overlap inside it by enough channels for any signal within the drift range (`n_overlap: 'auto'`, the new default), and each hit is kept only by the gulp holding the midpoint of its drift path. Signals crossing a gulp edge are no longer cut short or lost, and are not duplicated. Every gulp is full size, so GPU buffers are allocated once.
- **Edge blanking** (`blanking.blank_edges`): `blank_edges` now zeroes channels at each coarse-channel edge, located by absolute channel index, instead of at every gulp edge, which left holes inside each coarse channel. `mode='gulp'` keeps the old behaviour.
- **Boxcar trials and the smearing correction** (`dedoppler.apply_matched_filter`, `kernels/smear_corr.py`): the dedoppler runs once per gulp (and blanking pass); each boxcar width is then a filter pass on the dedoppler plane, since a frequency boxcar commutes with the shift-and-sum. The width and smearing boxcars are applied as one CUDA filter (their convolution), normalised by the root sum of squared weights, so S/N stays calibrated when both are used. The "Not sure yet" warning is gone. DDSK is computed on the unfiltered plane.
- **Moving-median bandpass** (`normalize.moving_median_bandpass`, new): the default bandpass is now a mask-aware moving median with linear extrapolation at the edges, with MAD noise estimation (`preprocess.bandpass.method: moving_median`, `noise_model: mad`). It is more robust to strong narrowband signals and RFI than the moving average, so hit S/N changes slightly. `bandpass.method: moving_average` gives the previous behaviour.
- The `stepped` plan docs wrongly said it searched beyond `max_dd`; it stops at `max_dd`, and the docs now say so.

### New features
- **Schema-validated config** (`hyperseti/config_schema.yml`, new): options are grouped by stage (`preprocess`, `dedoppler`, `hitsearch`, `pipeline`, `screening`, `output`), with nested groups such as `preprocess.bandpass` and `preprocess.sk_flag`. `merge_config()` expands shorthands (`bandpass: moving_average`, `sk_flag: true`), migrates the old flat keys (`bandpass_n_points`, `noise`, `blank_hits`, ...) with a `DeprecationWarning`, fills in the defaults and validates the result, rejecting unknown keys, wrong types and out-of-range values with one `ValueError` that lists every problem.
- **`hyperseti_check_config`** (new command-line tool): validates a YAML config or preset, with optional overrides, and prints it with the defaults filled in (`--changed-only`, `--yaml`). The exit status is 1 for an invalid config.
- **Agent support**: `AGENTS.md` (with `CLAUDE.md` importing it) tells AI coding agents how to set up, test and change hyperseti. `skills/hyperseti/` is an Agent Skill (`SKILL.md` plus config and hit-table references) that tells agents how to use the package. `hyperseti-mcp` (`hyperseti/mcp_server.py`, new `mcp` extra and pixi environment) is an MCP server whose tools check the GPU, inspect a data file, validate a config, run a search or cadence search, read, screen and convert hit tables, and plot a hit as a PNG. It also serves the config schema, presets and hit-table columns as resources. `HYPERSETI_MCP_ROOTS` limits the directories it may use. `get_config`, `run_search` and `search_cadence` take `set_values` (any option by dotted key), `get_config` returns the config's no-effect warnings, `list_observations` reports the database format, and a hit-database output path that holds something other than a hit database is refused.
- **Parallel and multi-file searches**: `find_et(..., prefetch=True)` reads the next gulp in a background thread while the GPU searches the current one; `gpu_id=[0, 1]` splits the gulps of one file between one worker process per GPU. `hyperseti.survey` (new) adds `find_et_batch()` (many files, one worker per GPU, hits gathered in one hit database), `iter_find_et()` and `run_cadence()` (scans searched in parallel, then a cadence event search).
- **`findET`**: takes several inputs (a survey into one hit database), `--cadence ABACAD` (end-to-end cadence search with `--cadence-method`, `--off-threshold`, `--events-out`), `--output-type`, `--n-overlap`, `--screening`, a GPU list (`-g 0,1`), `--out-dir` per-file outputs and search overrides (`--max-dd`, `--threshold`, `--kernel`, ...). A config file is optional, and the default output is `<input>.hitdb` instead of `./hits.csv`. `findET.run()` returns the results for scripting; the console entry point exits with status 0.
- **Hit databases append**: `find_et` opens hit databases in append mode and stores each search as one observation (`obs_id`, default the file basename), replacing only that observation (`overwrite_obs=False` raises instead).
- **Barycentric `.dat` frequencies** (`hyperseti/barycentric.py`, new): `Corrected_Frequency` in `.dat` files is the barycentric frequency (offline astropy, built-in telescope locations); `freq_start`/`freq_end` are the frequency range the signal occupies (drift path plus extent). `tsdat` now uses the same writer and no longer needs blimpy. `--no-barycentric` / `config['output']['barycentric']` turn it off.
- **Stamps** (`hyperseti/io/stamps.py`, new): `write_stamps()` / `read_stamps()` store per-hit cutouts (raw or S/N-normalised) in one HDF5 file; `HitBrowser.to_stamps()`, `hsconvert --to stamps`, and `find_et` output `*.stamps.h5`. (seticore's `.stamps` hold raw voltages, which filterbank input cannot provide.)
- **Injection-recovery and sensitivity** (`hyperseti/injection.py`, new): `make_background`, `inject_signals`, `injection_recovery`, `recovery_summary`, `plot_recovery`, and `min_flux_density` / `min_eirp` / `sensitivity` (Enriquez et al. 2017).
- **Multi-beam**: `incoherentPower` in `.hits` output is the incoherent sum over beams along the hit's drift path (`hit_writers.incoherent_power`); screening rule sets can include a `multibeam:` section that flags signals seen in many beams (new `multibeam` and `beam_contrast` flags and a bundled `multibeam` rule set). Rule sets can be combined as a list.
- **Moving-bandpass cutouts**: hits record the moving-average or moving-median window and per-gulp centre and spread, so `HitBrowser.extract_hit()` / `view_hit()` re-normalise cutouts as the search did.

### Performance and internals
- **Start-up**: `import hyperseti` loads public names on first use, and scikit-learn, matplotlib.pyplot and astropy.coordinates are imported only when needed: `import hyperseti` drops from 2.5 s to about 1 s, and a Voyager `findET` run in the comparison harness from 6.9 s to about 3 s.
- Extra boxcar widths no longer need extra dedoppler-plane-sized buffers.
- `KernelManager` and `EventSearch` are abstract base classes with documented contracts (`grid`, `block`, `nbytes`, `free()`; `EventSearch.empty_events()`); `hyperseti.filter` exposes `boxcar_filter`, `boxcar_smear_sumsq` and `matched_filter_norm` as pure array functions; `apply_boxcar` raises `ValueError` for an unknown mode.
- `find_et_cadence` accepts configs without a `hitsearch` section.

### Plotting & Visualisation Overhaul
- **Fixes** (`hyperseti/plotting.py`, `hyperseti/hit_browser.py`):
  - Image pixels are now centred on their channel / frequency / drift-rate value. Before, every extent was off by half a pixel, so overlaid hits sat on pixel edges. Channel extents now start at `c0 - 0.5`.
  - `overlay_hits()` no longer zooms the plot out to fit hits that lie outside it (`keep_limits=True`).
  - `overlay_hits()` on a `driftidx` axis now maps each hit's drift rate onto that plot's own drift grid. Before, it used the pipeline's `driftrate_idx`, which is wrong for postage-stamp dedoppler plots.
  - Waterfall drift paths now use the plotted observation's length, not the hit's `f_end`.
  - `overlay_hits()` draws all drift paths as one artist, so overlays with thousands of hits stay fast.
  - `overlay_hits()` now raises a clear error when the axis mode needs plot metadata it doesn't have. Before, it silently drew MHz values on a Hz axis.
  - `plot_event()`: every panel uses one frequency reference (the event frequency), so `sharex` is correct across scans with different `fch1`.
  - `plot_event()`: a scan whose band misses the event window shows a note instead of unrelated channels.
  - `plot_event()`: the highest-S/N matched hit is overlaid in each scan, and file-backed cutouts are copied before the file is closed.
  - `view_hit()`: the dedoppler is computed on a stamp widened by the maximum drift, then cropped back to the waterfall's channels. Dual panels now line up and have no edge artefacts.
  - `view_hit()` calls `tight_layout()` only on figures it creates, and checks the `ax` tuple in dual mode.
  - Bad `plot=` values now raise `ValueError` (was `RuntimeError`).
  - Wrong axis and data combinations (e.g. `time_elapsed` on a dedoppler array) and out-of-range `beam_id` now raise clear errors.
  - `imshow_*` arguments after `yaxis` are keyword-only. Before, stray positional `*args` reached `pcolormesh`.
  - `transform=` replaces the undocumented `apply_transform` kwarg; `apply_transform=` still works.
- **New features**:
  - `PlotAxes`: one coordinate model, stored on each axes, that converts channels, frequencies, drift rates and times to plot coordinates.
  - `fbin=` (int or `'auto'`) and `fbin_func=` (`'max'` by default) bin channels for full-band images without losing narrowband signals.
  - `f_ref=` sets the reference frequency for `xaxis='frequency'`. Also new: `show_spectrum=True` (a time-integrated spectrum panel aligned above the image), `colorbar_label=` and `title=`.
  - `plot_spectrum()`: 1D spectra (mean, max, sum or std over time or drift). `overlay_hits()` draws hits on it as vertical lines.
  - `plot_hits()` / `HitBrowser.plot_hits()`: a hit-table overview scatter (frequency vs drift rate, coloured by S/N).
  - `overlay_hits()` options: `color_by=` (colour by a hit-table column), `annotate=` (label hit indexes) and `show_extent=` (draw `extent_lower`/`extent_upper`, on by default in `view_hit`).
  - `plot_event()` options: `share_clim=True` (one colour scale and colorbar across scans) and an event title.
  - `HitBrowser.view_hits(plot='dual')`: two-panel contact sheets.

- Added `CadenceResult` rich return object from `find_et_cadence` (with `.summary()`, `.find_events()`, `.label_hits()`, `.view_event()`, `.plot_hits()`, `.browse_scan()`, `.to_db()`, plus tuple unpacking `(events, scans)`), `DataArray.sel_freq()`, `default_config()` / `resolve_config()` / `CONFIG_PRESETS`, diagnostics & summary plotting helpers (`plot_hit_summary`, `plot_screening_summary`, `plot_cadence_diagnostics`, `plot_waterfall_and_dedopp`, `HitBrowser.screen()` / `summary()` / `plot_summary()` / `plot_hits()` / `view_hit(plot='triple', overlay_nearby=True)`), complete Google-style docstrings and type annotations, and three end-to-end Voyager 1 tutorials (`docs/tutorials/`).

### Refactoring & Code Cleanup
- Consolidated configuration preset resolution and override handling in `hyperseti/config.py` (`io/load_config.py` kept as a compatibility shim), fixed `n_blank <= 1` (`blank_hits=None`) and `poly_fit > 0` override handling, and fixed empty/non-dict YAML handling in `load_config()`.
- Added shared array/CUDA/uniform-filter helpers in `hyperseti/gpu.py`, case-insensitive lazy level tracking in `hyperseti/log.py`, and pre-bound `load_data` / `load_config` on `hyperseti.io` to prevent PEP 562 submodule shadowing.
- Fixed `DataArray` metadata round-tripping (`TimeScale.time_start`, `units`, `slice_info`, `parent_shape`), `sel_freq` descending `foff` symmetry, `DimensionScale` unit adoption and arithmetic, `coarse_channel` `nfpc` precedence, single-open `filterbank` header parsing, and extracted shared cutout normalization (`normalize_cutout`), `.dat` row formatting (`format_dat_row`), CPU dedoppler (`dedoppler_cpu`), and `SignalExtentMan`.
- Hardened `screening.py` (`PathLike` rules, negative `beam_idx` in `multibeam_coincidence`, unknown-key warnings, scoped multibeam application), refactored `cadence_cluster.py` shared helpers + non-finite kinematics filtering + post-claim `max_gap` re-split, and simplified `cadence.py` (`Scan.resolve_path`, lazy clustering imports, unified `EventSearch.empty_events`, fixed `CadenceResult` helpers).
- Updated `plotting.py` (`apply_transform` in `plot_event` `share_clim`, OFF-beam inheritance, `plot_cadence_diagnostics` validation, empty summary titles, aligned `plot_waterfall_and_dedopp`) and `hit_browser.py` (`extract_hit` `attrs['preprocess']` & `S/N` units, sliced `DataArray` channel windows via `gulp_channel_offset`, lazy plotting imports).
- Updated Sphinx API reference, usage/pipeline guides, packaging metadata, and refreshed tutorial notebooks and `try_hyperseti.ipynb`.

### CPU-Only Installation & Non-GPU Support
- Made `cupy` optional in `pyproject.toml`, adding optional extras (`gpu`, `cuda12`, `cuda13`, `cuda11`, `capnp`) so users can install and import `hyperseti` on CPU-only machines (e.g., laptops, macOS, login nodes).
- Decoupled top-level `cupy` imports via `hyperseti.gpu` (`HAS_CUPY`, `require_cupy`, `is_cupy_array`, `to_numpy`, `as_gpu`) with actionable `ImportError` guidance when GPU-only entry points (`find_et`, `GulpPipeline`, `hitsearch`, `findET`) are invoked without CuPy.
- Added native CPU (NumPy/SciPy) support for `normalize()`, `moving_average_bandpass()`, and `apply_boxcar()` alongside GPU arrays.
- Deferred GPU kernel imports in `pipeline.py` and `findET.py` so `hyperseti.pipeline`, `hyperseti.findET`, `findET --help`, and `findET --version` work without CuPy.
- Re-exported CPU-friendly APIs directly from top-level `hyperseti` (`DataArray`, `from_metadata`, `split_metadata`, `load_data`, `from_h5`, `from_fil`, `HitDatabase`, `HitBrowser`, `imshow_waterfall`, `imshow_dedopp`, `overlay_hits`, `plot_event`, `screen_hits`, `describe_flags`, `find_events`, `find_et_cadence`).
- Updated `hyperseti.convert.load_hit_table()` to close `HitDatabase` handles with a context manager.

### HitBrowser, HitDatabase & Plotting
- **HitBrowser** (`hyperseti/hit_browser.py`):
  - Added `filter()`, `query()`, `sort_values()`, `head()`, `view_hits()` contact sheets, `interact()` notebook widget, `to_csv()`, `to_dat()`, `to_hits()`, context-manager support (`with ...` / `close()`), and `_repr_html_()`.
  - Added pure-CPU `_dedoppler_stamp_cpu()` so `view_hit(..., plot='dedoppler'|'ddsk'|'dual')` works without a GPU.
  - Fixed drift-padding unit scaling (`drift_rate * t_elapsed / f_step`), band-edge clamping, multi-beam `b{beam_idx}_` lookup in `extract_hit()`, and signed drift step resolution (`abs(delta_dd)`).
  - Updated `to_db()` defaults (`mode='a', overwrite=False`) to prevent accidental overwriting of multi-observation databases.
- **HitDatabase** (`hyperseti/io/hit_db.py`, `hit_db_schema.yml`):
  - Added `mode='a'` append support, `add_obs(..., overwrite=False)`, `remove_obs()`, `summary()`, `to_dataframe()`, `query()`, `browse_obs(data_dir=...)` relocation fallback, context-manager/len/contains/getitem/repr helpers, `lzf` HDF5 compression, and optional `getpass.getuser()` (`include_user=True`) / `created_at` metadata.
  - Fixed schema units for `frequency_step` / `driftrate_step` (`Hz` / `Hz/s`) and `^b(\d+)_(\w+)$` regex pattern matching.
- **Plotting** (`hyperseti/plotting.py`):
  - Converted figure-creating plotting functions (`imshow_waterfall`, `imshow_dedopp`) to return `(fig, ax)` and accept `ax=`, `percentile=`, `log=` (while `overlay_hits` returns `ax`), still registering `plt.sci(im)` for pyplot workflows.
  - Replaced `imshow` with `pcolormesh` for non-uniform (`stepped`) drift-rate axes and fixed sub-2 Hz floating-point extent calculation in `_get_extent()`.
  - Upgraded `overlay_hits()` to plot drift trajectories on waterfalls (`t` vs `f(t)`) and markers on dedoppler plots; added `plot_event()` for cadence stamp plotting.

### Cadence Event Search & Hit Screening
- **HDBSCAN Cadence Search** (`hyperseti/cadence.py`, `hyperseti/cadence_cluster.py`):
  - Added `HDBSCANEventSearch` (`method='hdbscan'`) and `label_hits()` combining $O(N \log N)$ pre-filtering (`prefilter_candidates`), midpoint-frequency + SK/property HDBSCAN track clustering, drifting/static frequency comb detection, and non-local property clustering.
- **SeticoreEventSearch & Cadence Runner** (`hyperseti/cadence.py`):
  - Upgraded `SeticoreEventSearch` with NumPy/searchsorted indexing (preserving integer hit column dtypes), multi-beam isolation (`beam_idx`), drift-interval overlap checking in Step 3 (`count_overlap`), optional `max_drift_diff`, empty-`scans` guards, and typed empty DataFrames.
  - Fixed `find_et_cadence()` to close each `HitBrowser` via `try...finally` and reject a single `filename_out` across multi-scan cadences.
- **Hit Screening** (`hyperseti/screening.py`):
  - Vectorized per-hit parameter arrays using typed `float64`/`bool` arrays instead of `dtype=object` arrays.
  - Added `reject_nan: bool = True` (fail-closed handling for `NaN` values in `blk_sk`, `hit_sk`, `flag_frac`), safe `telescope_id` parsing (`NaN`/floats/names), single-sided `zero_drift_low`/`zero_drift_high` boundary fixes so `drift_rate == 0.0` is vetoed, and `zero_drift_tol: None` fallback.

### CUDA Kernels, Signal Processing & Pipeline
- **CUDA Kernels & Blankers** (`hyperseti/kernels/`, `hyperseti/blanking.py`, `hyperseti/utils.py`):
  - Fixed `KernelManager.info()` and removed global `mempool.free_all_blocks()` from `KernelManager.__del__()`.
  - Replaced 2-pass NMS in `peak_finder.py` with single-pass `filterAdjacentKernel`, `NaN` propagation guards, and workspace `keep_mask_gpu`.
  - Parallelized and shared-memory-tiled `smear_corr.py` with `cp.empty` workspace reuse.
  - Added `D_TILE=4` register tiling and `n_valid`/`S1 == 0` SK guards in `kernels/dedoppler.py`.
  - Fixed `blank_hits.py` and `blanking.py` (64-bit shift arithmetic, inclusive clamped edge padding, empty DataFrame guards, CPU `blank_hit` bounds checks, and `blank_hits()` MHz/Hz `Quantity` conversion).
  - Updated `@timeme` in `utils.py` to use `perf_counter()` with CUDA stream synchronization and `functools.wraps`.
- **Signal Processing & Pipeline** (`hyperseti/kurtosis.py`, `hyperseti/normalize.py`, `hyperseti/dedoppler.py`, `hyperseti/hits.py`, `hyperseti/rfi.py`, `hyperseti/pipeline.py`, `hyperseti/findET.py`):
  - Unified `rfi.n_accumulations` (`max(1, round(2 * tsamp * |df|))`).
  - Fixed `kurtosis.py` (`float64` accumulation, Nita & Gary 2010 generalized SK variance, GPU thread race fix, 2D beam padding fix).
  - Stabilized polynomial bandpass fitting on rescaled `[-1, 1]` coordinates, added 2D mask support and in-place `nan_to_num` in `normalize.py`.
  - Fixed `dedoppler.py` (`uniform_filter1d` import, narrow `[min_dd, max_dd]` bounds, avoided `preprocess` deepcopy, signed `dedoppler_simple` shifts).
  - Replaced per-hit GPU sync loop in `hits.py` with `signalExtentKernel`, fixed `threshold < 5`, MHz extent units, slice origin (`fs.start is None`), and optional `use_physical_drift` in `merge_hits()`.
  - Fixed `block_sk` (`posinf`/`neginf`) and batched `hit_features` with `blank_mask` support in `rfi.py`.
  - Fixed `GulpPipeline` / `find_et` (`mm_sc` pass-through, `blank_hits: False`, scalar blanking options, skip final blanking, `n_overlap` dedup, 0-hit screening, `log_output` path/cleanup) and added missing `--config` check in `findET.py`.

### Core Data Model, Security & Packaging
- Fixed `DimensionScale`, `TimeScale`, `ArrayBasedDimensionScale`, and `DataArray` slicing/indexing/nested `sel()`, `iterate_through_data()` edge cases, `attrs` isolation, `beam_id` step (`1`), and resource `close()` cleanup (`hyperseti/dimension_scale.py`, `hyperseti/data_array.py`).
- Added `os.PathLike` support in I/O loaders, switched config/schema YAML loaders to `yaml.safe_load`, fixed `write_dat`/`write_hits_capnp` file handle leaks and partial coarse-channel clamping, fixed `tsdat.py` (`foff * 1e6`), `log.py` mutable defaults, and `test_data/__init__.py` `fch1` (`hyperseti/io/`, `hyperseti/tsdat.py`, `hyperseti/log.py`).
- Raised minimum Python to `>=3.11` and updated dependency floors in `pyproject.toml`, `docs/requirements.txt`, and `requirements.yaml` to resolve all 72 GitHub Dependabot alerts; removed obsolete `hyperfrost`, `codecov`, `pytest-runner`, and `pytest-codecov` references.
