# AGENTS.md

Guidance for AI coding agents working on the hyperseti code base. To learn how to
use hyperseti (run a search, read hits), read `skills/hyperseti/SKILL.md`. To understand
deliberate algorithmic and architectural decisions (and why certain techniques from other
SETI pipelines are intentionally avoided), read `DESIGN_NOTES.md` before proposing
changes or explaining code behaviour. To call it as a set of tools, use the MCP server
(`hyperseti-mcp`, see below).

hyperseti is a GPU-accelerated (CuPy/CUDA) search for narrowband technosignatures in
radio spectrometer data (filterbank `.fil` and HDF5 `.h5`). The search runs in gulps:
preprocess (edge preflags, DC spike, SK flagging, bandpass flattening, and normalization),
dedoppler (ESAM `jetsum` kernel by default, or brute-force `ddsk` / `dedoppler`, with
optional boxcar or Lorentzian width trials), peak finding (iterative blanking, comb
blanking), then signal classification, optional RFI screening, and cadence (ON/OFF)
event search. The config sections follow the same order.

## Environments

There are two supported ways to get a working environment. Both use the repo's own
`pyproject.toml`.

| Tool | CPU | GPU (CUDA 12 driver) |
|---|---|---|
| pixi | `pixi run test` | `pixi run -e gpu test` |
| uv | `uv sync && uv run pytest` | `uv sync --extra cuda12 && uv run --extra cuda12 pytest` |

- The pixi environments are `default` (CPU, tests), `gpu` (CuPy, pycapnp, tests),
  `mcp` (`gpu` plus the MCP SDK), and `docs`.
- If this checkout sits inside a larger pixi workspace, running `pixi` from inside the
  repo uses the repo's `[tool.pixi]` tables, not the outer workspace. Pass
  `--manifest-path` to choose the other one.
- The default `dedoppler.kernel: jetsum` uses the jetsum package from PyPI, a regular dependency that installs without
  CuPy. `test/test_jetsum_kernel.py` skips its GPU tests without CuPy.
- After changing dependencies in `pyproject.toml`, update both lockfiles:
  `pixi install -e <env>` (rewrites `pixi.lock`) and `uv lock` (rewrites `uv.lock`).
  CI runs `uv sync --locked`, so a stale `uv.lock` fails CI.

## Tests

- `test/` is flat (`test_*.py`). pytest settings live in `pyproject.toml`
  (`addopts = "--verbose --cov=hyperseti"`); add `--no-cov` for faster local runs.
- Without CuPy, `test/conftest.py` skips the GPU-only modules listed in
  `GPU_ONLY_MODULES`. Single GPU tests use `pytest.mark.skipif(not HAS_CUPY, ...)`.
  `test/test_cpu_only.py` checks that the CPU-only surface still imports and works
  without CuPy: keep it passing.
- Many tests use the Voyager 1 test files (about 50 MB each). `import hyperseti.test_data`
  looks for them in `$HYPERSETI_VOYAGER_DIR`, then `$HYPERSETI_TEST_DATA`, then
  `../../seti_benchmarking/voyager` relative to the repo root, and downloads them from
  bldata.berkeley.edu into the astropy cache if none has them. Set
  `HYPERSETI_VOYAGER_DIR` to a local copy to avoid the download.
- Run one file while iterating: `pixi run -e gpu pytest test/test_pipeline.py --no-cov -q`.
- CI: `tests.yml` (CPU, Python 3.11–3.13, uv, with the `mcp` extra), `gpu-tests.yml` (self-hosted GPU runner,
  pixi `mcp` environment, pushes to master), `docs.yml`, `release.yml`, and `docker.yml`.

## Code layout

| Path | What it holds |
|---|---|
| `hyperseti/__init__.py` | Public API. Most names load lazily (PEP 562); GPU-only names are in `_GPU_ONLY` |
| `hyperseti/pipeline/` | Which steps run, on what data and GPU: `search.py` (`find_et()`, the main entry point), `runtime_config.py`, `gulps.py` (gulp planning), `workers.py` (`search_gulps`), `gulp_pipeline.py` (`GulpPipeline`), `survey.py` (`find_et_batch`). Import from `hyperseti.pipeline` |
| `hyperseti/config/` | `config_schema.yml`, `defaults.py` (`DEFAULT_CONFIG`, the `standard` preset, and `PRESET_CHANGES`), `validation.py`, `migration.py` (`migrate_config`), `overrides.py`, `resolve.py` (`resolve_config`), `checks.py` (`config_warnings`), `values.py` (`is_auto`). Import from `hyperseti.config` |
| `hyperseti/processing/` | The processing steps, one subpackage per config section. Import from the subpackage, e.g. `from hyperseti.processing.dedoppler import dedoppler` |
| `hyperseti/processing/preprocess/` | One module per step: `preflag.py` (with `flags/*.yaml`), `dc_spike.py`, `flagging/` (`FLAGGING_METHODS` registry: `sk`, `iqrm`, `sumthreshold`), `normalize.py` and `bandpass.py`, `blank_extrema.py`, `block_sk.py` |
| `hyperseti/processing/dedoppler/` | `transform.py` (`dedoppler`), `plans.py`, `smearing.py`, `jetsum.py` (adapter for the default kernel; GPU only) |
| `hyperseti/processing/hitsearch/` | `search.py` (`hitsearch`), `merge.py`, `features.py`, `blanking.py`, `comb.py` |
| `hyperseti/processing/classification/`, `screening/`, `output/` | `classify.py` with `catalogs/*.yaml`, `screen.py` with `rules/*.yaml`, `write.py` (`write_hit_output`) |
| `hyperseti/core/` | `DataArray` and its dimension scales |
| `hyperseti/observation/` | Telescope IDs (`telescopes.py`), coarse channels (`coarse_channel.py`), rest frames (`barycentric.py`: `REST_FRAMES`, `add_rest_frame` for the `f_corrected` column) |
| `hyperseti/utils/` | Shared helpers: `gpu.py`, `log.py`, `lazy.py`, `timing.py`, `filter.py`, `drift.py` (the drift-path definition), `extent.py`, `stats.py`, `masks.py` |
| `hyperseti/kernels/` | CUDA kernels via CuPy (import CuPy at module level, so GPU only) |
| `hyperseti/io/` | Readers (`load_data`, `from_h5`, `from_fil`, `bitshuffle.py` for GPU HDF5 decompression), `HitDatabase` (Parquet or HDF5), writers (.dat, .hits, stamps) |
| `hyperseti/viz/` | `hit_browser.py` (`HitBrowser`), `plotting.py` facade, `_axes.py`, `spectra.py`, and `summary.py` (work on CPU) |
| `hyperseti/cadence/` | ON/OFF cadence event search: `scan.py`, `base.py` (`EventSearch` registry, `find_events`), `seticore.py`, `hdbscan.py` with `cluster.py`, `track.py`, `data_check.py` (`check_events`: events against the OFF data), `result.py`, `run.py` (`find_et_cadence`, `run_cadence`). Import from `hyperseti.cadence` |
| `hyperseti/cli/` | Command-line tools: `findET.py`, `convert.py` (`hsconvert`), `tsdat.py`, `check_config.py`, `convert_hitdb.py` |
| `hyperseti/mcp/`, `hyperseti/mcp_server.py` | MCP server for agents (`hyperseti-mcp`; `mcp_server.py` is the facade) |
| `docs/` | Sphinx + MyST docs; `docs/usage/` is the user guide |

## Conventions

- `from __future__ import annotations`, PEP 604 unions, and CuPy/setigen/matplotlib
  types imported under `TYPE_CHECKING`.
- Google-style docstrings (`Args:`, `Returns:`, `Raises:`) with types in parentheses.
  Sphinx uses napoleon with Google style only.
- Logging uses logbook through `hyperseti.utils.log.get_logger('hyperseti.<module>')`. Do not
  use `print` in library code. The default handler writes to `stdout`.
- `hyperseti/utils/`, `core/`, `observation/` and `config/` must not import `processing/` or the pipeline at
  module level, and `processing/` must not import the pipeline.
  Logger names are fixed strings (`'hyperseti.<module>'`), so they do not change when a file moves.
- Keep the CPU-only surface free of CuPy imports. Import `cupy` through `hyperseti.utils.gpu`
  (`HAS_CUPY`, `require_cupy`, `array_module`) rather than directly, except in `kernels/` and
  `processing/dedoppler/jetsum.py`.
- Config changes need three edits that agree: `DEFAULT_CONFIG` in `config/defaults.py`, the field
  in `config/config_schema.yml` (type, default, description), and the `docs/usage/config.ipynb`
  notebook (`schema_defaults() == DEFAULT_CONFIG` is tested). Unknown keys are always validation
  errors. Renaming or moving a key also needs a `Move` in `LEGACY_MOVES` (or a custom step
  in `migrate_config`), so old YAML files and configs stored in hit databases still load
  with a `DeprecationWarning`; do not silently drop legacy keys.
- Values derived from the data or header are the string `'auto'` (schema type `auto`), not
  `None`; `None` is only an input alias. Code that passes a config value on to a function
  expecting `None` must use `none_if_auto()` / `is_auto()` from `hyperseti.config`.
- A step that chooses between algorithms has a `method` key and one options block per
  algorithm, listed under `methods:` beside `fields:` in the schema. Only the selected
  block is used; `hyperseti_check_config` folds the others. `GulpPipeline.preprocess()`
  calls one method per step (`_preflag`, `_dc_spike`, `_flag`, `_normalize`, ...), each
  reading only its own config node; keep new steps in that pattern.
- Golden test: `test/test_config_v2_pipeline.py` checks that old and new configs give
  identical hit tables. A config change that is meant to change no results must keep it
  passing.
- Changes to search results (hit counts, S/N, defaults) go under
  'Search behaviour (changes results)' in `CHANGELOG.md`, under the topmost (unreleased)
  version heading. Entries are bullets led by `Name (where):` and a verb.
- No linter is configured. Match the surrounding style.

## Traps

- For the brute-force `ddsk` and `dedoppler` kernels, the dedoppler plane needs about
  `N_drift x N_chan x 4` bytes of GPU memory (`8` bytes for `ddsk`); the default `jetsum`
  kernel does not store the plane. Reduce `gulp_size` rather than raising limits when a
  test runs out of memory.
- Without bandpass flattening, real Green Bank data gives hundreds of false hits at the
  coarse-channel edges. The default is `preprocess.normalize.bandpass.method: moving_median`.
- `find_et()` returns a `HitBrowser` that keeps the input file open. Use it as a context
  manager or call `.close()`.
- A new hit database (`.hitdb`) is a directory of Parquet files, not a file: clean it up
  with `shutil.rmtree`, not `os.remove`. Names ending in `.h5` / `.hdf5`, and existing HDF5
  databases, use the older one-file HDF5 layout (`HitDatabase.format` says which).
- S/N in hyperseti is the dedoppler path sum of normalized data divided by sqrt(N_time).
  It is not directly comparable with turboSETI or seticore S/N.

## MCP server

`hyperseti-mcp` exposes searches, hit tables, screening, and plots as MCP tools over
stdio. From a clone, run it with `pixi run -e mcp hyperseti-mcp` or
`uv run --extra mcp --extra cuda12 hyperseti-mcp`.
Set `HYPERSETI_MCP_ROOTS` (paths separated by `:`) to limit which directories it may read and
write; every path in a tool's arguments or config is checked against it. Its tests are in `test/test_mcp_server.py` and are skipped when the `mcp` package
is missing.
