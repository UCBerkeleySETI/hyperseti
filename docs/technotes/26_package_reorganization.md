# Reorganizing hyperseti into layered subpackages

**package layout, import boundaries, helper unification, and test consolidation in branch `dev-xmas26-p6`**

*Note ID: TN-26 · Published: 2 January 2027 · Prepared with AI assistance*

## 1. Introduction

Between releases 1.2 and 2.0.0, `hyperseti` added schema-validated configuration ([TN-15](15_config_v2_and_parquet_hitdb.md)), GPU flagging algorithms ([TN-16](16_normalization_and_gpu_flagging.md)), rest-frame corrections ([TN-17](17_rest_frame_corrections.md)), an MCP server ([TN-19](19_agent_support_and_mcp_server.md)), comb-aware blanking and classification ([TN-20](20_comb_aware_blanking.md)), and the `jetsum` kernel ([TN-24](24_jetsum_kernel.md)). Most of those additions landed as flat modules in the package root. On `origin/master` (`08f4a69`), 35 of the 64 Python files in `hyperseti/` (20 723 of 26 716 lines, or 77.6%) sat directly at the top level, five modules exceeded 1400 lines (`mcp_server.py` at 2024 lines, `cadence.py` at 1703 lines, `config.py` at 1625 lines, `pipeline.py` at 1449 lines, and `plotting.py` at 1414 lines), and circular imports had formed across processing stages and I/O modules. The test directory had grown in parallel to 65 `test_*.py` files, including 19 chronological review and bugfix catch-all files, and emitted 140 warnings during a standard run.

Here, we document the codebase reorganization carried out on branch `dev-xmas26-p6` (13 commits, `6eb15f3`..`5b5d633`, touching 245 files with 18 844 insertions and 17 769 deletions). This note is written for `hyperseti` developers and maintainers reviewing the architecture ahead of the 2.0.0 release. It has four goals:

1. Record the new layered subpackage layout and its quantitative effect on module size and structure.
2. Document the dependency rules now enforced statically against import cycles, CuPy leakage, and cross-subpackage private imports.
3. Summarize the bug fixes, helper unifications, and module decompositions completed alongside the move.
4. Report the consolidation of the test suite, breaking changes, verification results, and remaining technical debt.

The reorganization leaves top-level imports from `hyperseti`, logger names, and search algorithms unchanged while breaking internal submodule import paths without compatibility shims. All 736 GPU and CPU tests, 61 MCP server tests, and 599 CPU-only collected tests pass with zero warnings emitted by `hyperseti`.

| Document | Title / role |
| :--- | :--- |
| [TN-02](02_the_data_array.md) | `DataArray` and dimension scales, now under `hyperseti.core` |
| [TN-11](11_gpu_kernels_and_blanking.md) | CUDA kernel managers and iterative hit blanking |
| [TN-15](15_config_v2_and_parquet_hitdb.md) | Schema v2 configuration and Parquet hit databases |
| [TN-19](19_agent_support_and_mcp_server.md) | Agent skill and MCP server, now under `hyperseti.mcp` |
| [TN-20](20_comb_aware_blanking.md) | Comb-aware blanking and post-search classification |
| [TN-24](24_jetsum_kernel.md) | Joint boxcar and smearing search with `jetsum` |

*Table 1. Related `hyperseti` technical notes covering components reorganized in this work.*

## 2. Layered package architecture

The package layout now mirrors the data flow of a search and separates low-level array primitives from GPU kernels, pipeline orchestration, and user interfaces. Only four Python files (1241 lines, or 4.5% of the package) remain in the package root: `__init__.py`, `version.py`, `injection.py`, and a thin re-export facade in `mcp_server.py`. Table 2 compares the package breakdown on `origin/master` against the reorganized state on `dev-xmas26-p6`.

| Subpackage | Files before | Lines before | Files after | Lines after | Largest file after (lines) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `<root>` | 35 | 20 723 | 4 | 1241 | `injection.py` (1119) |
| `core` | 0 | 0 | 3 | 1124 | `dimension_scale.py` (579) |
| `observation` | 0 | 0 | 4 | 642 | `barycentric.py` (381) |
| `utils` | 0 | 0 | 12 | 1384 | `log.py` (238) |
| `config` | 0 | 0 | 9 | 1716 | `migration.py` (523) |
| `io` | 12 | 2260 | 11 | 2223 | `hit_db.py` (979) |
| `kernels` | 10 | 2507 | 9 | 1993 | `peak_finder.py` (470) |
| `processing` | 0 | 0 | 31 | 5883 | `hitsearch/comb.py` (1272) |
| `pipeline` | 0 | 0 | 7 | 1633 | `gulp_pipeline.py` (656) |
| `cadence` | 0 | 0 | 9 | 3216 | `cluster.py` (1360) |
| `viz` | 0 | 0 | 6 | 2355 | `hit_browser.py` (897) |
| `cli` | 0 | 0 | 6 | 1191 | `check_config.py` (518) |
| `mcp` | 0 | 0 | 9 | 2126 | `tools_search.py` (561) |
| `flagging` | 3 | 421 | 0 | 0 | Moved into `processing/preprocess/flagging` |
| `test_data` | 1 | 216 | 1 | 216 | `__init__.py` (216) |
| `thirdparty` | 3 | 589 | 3 | 589 | `sigproc.py` (306) |
| Total | 64 | 26 716 | 124 | 27 532 | `cadence/cluster.py` (1360) |

*Table 2. Python file and line counts by top-level subpackage in `hyperseti/` on `origin/master` (`08f4a69`) and `dev-xmas26-p6` (`5b5d633`).*

Within `processing/`, each subpackage corresponds to a section of the v2 configuration schema: `preprocess/` (with its bundled `flags/` YAML files), `dedoppler/`, `hitsearch/`, `classification/` (with `catalogs/`), `screening/` (with `rules/`), and `output/`. Moving `normalize` and `hitsearch` into `processing/` also removed the name collision between top-level functions (`hyperseti.normalize`, `hyperseti.hitsearch`) and identically named submodules, allowing the custom package-subclass workaround in `hyperseti/__init__.py` to be deleted.

Two deliberate algorithmic choices documented in `DESIGN_NOTES.md` were preserved unchanged throughout the restructuring. First, hit finding remains 1D peak finding with iterative drift-path blanking rather than 2D connected-component grouping, so weaker drifting signals crossing bright interference are not absorbed into a single island. Second, per-channel spectral kurtosis (SK) continues to exclude contaminated channels from normalization statistics rather than masking pixels before dedoppler, while path-wise SK (`ddsk` and `hit_sk`) provides the interference discriminant along candidate drift paths.

## 3. Enforcing boundaries and resolving cycles

Grouping files by directory is insufficient if modules still import upward across layers or pull CuPy into CPU-only paths. Figure 1 shows the dependency hierarchy enforced across `hyperseti/`.

```mermaid
flowchart TD
    L0["Foundation: core, observation, utils, config"]
    L1["I/O: io, thirdparty"]
    L2["GPU kernels: kernels (CuPy allowed)"]
    L3["Search stages: processing (jetsum.py allows CuPy)"]
    L4["Orchestration and interfaces: pipeline, cadence, viz, cli, mcp"]

    L4 --> L3
    L4 --> L1
    L4 --> L0
    L3 --> L2
    L3 --> L1
    L3 --> L0
    L2 --> L0
    L1 --> L0
```

*Figure 1. Layered dependency graph of `hyperseti/` subpackages. Edges point downward only; runtime `cupy` imports are confined to `utils/gpu.py`, `kernels/`, and `processing/dedoppler/jetsum.py`.*

Four concrete dependency defects were eliminated to establish this hierarchy:

1. Shared helpers were moved out of search stages into `utils/` (`drift.py`, `stats.py`, `masks.py`) and `observation/telescopes.py`, breaking the historical `dedoppler`/`rfi` and `kurtosis`/`flagging` import cycles.
2. The top-level `io` to `processing` cycle was broken by moving array-agnostic bandpass math to `utils/bandpass.py` and cutout normalization to `utils/cutout.py` (re-exported from `processing.preprocess`), updating `io/stamps.py` and `viz/hit_browser.py`.
3. The upward edge from `utils` into `kernels` was removed by relocating `get_signal_extents()` from `utils/extent.py` into `processing/hitsearch/extent.py`.
4. The `hyperseti_convert_hitdb` command-line entry point was moved from `io/hit_db.py` to `cli/convert_hitdb.py`, and `get_cli_logger()` was added to `utils/log.py` to replace the logger-level workaround in `cli/convert.py`.

Helpers shared across subpackages were promoted to explicit public names (`comb_blanking_active` in `config/values.py`, `split_config_overrides` in `config/overrides.py`, `extract_tel_ids` and `applies_mask` in `observation/telescopes.py`, `robust_stats` in `utils/stats.py`, and observation helpers in `processing/output/`). To prevent regressions, `test/test_cpu_only.py` now imports every CPU-safe module dynamically and runs an AST check (`test_layered_import_dag_and_cupy_boundary()`) that fails on any upward layer import, any runtime `cupy` import outside the three permitted locations, or any cross-subpackage import of a `_private` symbol.

## 4. Consistency fixes, GPU lifecycle, and decomposition

An architecture audit after the initial file moves identified duplicated math, GPU resource-lifetime gaps, and oversized modules. These were addressed across Phases 1 to 4 without altering the public search API.

### 4.1 Bug fixes and GPU resource hygiene

In `processing/hitsearch/comb.py`, we added `coherent_group_labels()` and excluded non-finite drift-path rows before summing so a single `NaN` cannot poison an entire pack. Unrelated non-periodic packs sharing a drift rate now split into distinct comb hits with per-pack `comb_tcorr`, and `_is_same_comb()` widens its adjacency gap to `max(max_gap_hz, 2 * low)` with a `low <= 0` guard for periodic combs spaced wider than `max_pack_gap_hz`. In `config/checks.py`, we removed a false warning on `hit_sk_limit` because `hit_features()` computes `hit_sk` for every kernel, and in `config/overrides.py` we enabled `--plan auto` on CLI parsers.

For GPU memory hygiene, `pipeline/workers.py::search_gulps()` now frees all `kernel_managers` inside a `finally:` block, and `KernelManager` implements `__enter__` and `__exit__` alongside a unified `__del__`. All MCP CuPy checks now route through `utils/gpu.py`. Inside the kernels, `BlankHitsMan` uses `ceil_div`, `JetsumMan.nbytes` accounts for Lorentzian template buffers, `_edges_from_above()` deduplicates edge scanning in `JetsumMan.extents()`, and an unused `_dummy_i32` workspace buffer in `signal_extent.py` was removed. Broad `except Exception:` blocks in `utils/timing.py` and `io/hit_db.py` were narrowed, and annotation-only `cupy` imports in `transform.py` and `search.py` were placed under `TYPE_CHECKING`.

### 4.2 Unified math and consistent contracts

Repeated formulas and divergent conventions were consolidated into single implementations:

- Spectral kurtosis: `compute_sk()` and `resolve_sk_column()` (`hit_sk` with fallback to `ddsk`) were added to `utils/stats.py` and adopted across dedoppler, hitsearch, screening, classification, cadence clustering, and plotting.
- Drift rates and midpoints: `auto_min_fdistance()` was centralized in `utils/drift.py`, `GulpPipeline.__init__` stopped mutating the caller's config dictionary in place, MCP `inspect_file` was routed through `calc_delta_dd()`, `dedoppler_simple()` was aligned to `drift_offsets()`, and `cadence/hdbscan.py` scan midpoints (`t_mid` and `f_mid`) were aligned to `0.5 * (n_time - 1) * tsamp` via `drift_denominator()`, matching `f_end`, `cadence/seticore.py`, and `injection.py`.
- Empty hit tables: `hitsearch()` now returns an empty `pandas.DataFrame` from `create_empty_hits_table()` when no hits are found, matching every other table-returning function in the package rather than returning `None`.
- Documentation parity: `skills/hyperseti/`, `docs/api.rst`, `docs/conf.py`, `examples/parkes_uwl.py`, and `notebook/try_hyperseti.ipynb` were updated to match the v2 schema and MCP package layout, guarded by `test_skill_docs_match_schemas_and_mcp()` in `test/test_config_v2.py`.

### 4.3 Module and function decomposition

Two remaining modules above 1400 lines were split behind thin facades preserving existing imports:

- `viz/plotting.py` (1412 lines) was split into `viz/_axes.py` (449 lines), `viz/spectra.py` (664 lines), and `viz/summary.py` (315 lines), leaving `viz/plotting.py` at 18 lines.
- `mcp_server.py` (2026 lines) was split into `hyperseti/mcp/` (`server.py`, `security.py`, `helpers.py`, `tools_search.py`, `tools_db.py`, `tools_analysis.py`, `tools_viz.py`, and `resources.py`), leaving `mcp_server.py` as a facade.

Two hotspot functions were also decomposed into focused private helpers: `harvest_comb_teeth()` in `processing/hitsearch/comb.py` (`_select_beam_candidates()`, `_harvest_candidate_groups()`, `_budget_comb_teeth()`, and `_merge_comb_summary()`) and `find_frequency_combs()` in `cadence/cluster.py` (`_collect_comb_edges()`, `_candidate_comb_spacings()`, and `_propose_comb_lattices()`).

## 5. Test suite consolidation and verification

Two classes of test debt obscured real failures before this work. First, 10 non-migration test files still passed deprecated v1 and 1.x config keys (`sk_flag`, `blank_edges`, `poly_fit`, `blk_sk`, `n_boxcar`, `n_blank`, `blank_hits`, and `merge_boxcar_trials`), generating nearly all of the 140 warnings seen in a full pytest run. Migrating those 10 files to canonical v2 keys left intentional migration coverage intact in `test_config_v2.py` and `test_config_v2_pipeline.py` while eliminating every `hyperseti` warning under `-W error::DeprecationWarning:hyperseti`.

Second, 19 chronological catch-all test files (such as `test_stage1_cpu.py` through `test_stage5_screening_cadence.py`, `test_bugfixes_all_phases.py`, and six `test_*_review_fixes.py` files) scattered regression tests across files named for past milestones rather than modules, and trapped several pure-CPU tests inside GPU-only files. All 19 catch-all files were folded into their owning domain modules, introducing seven focused modules (`test_cadence.py`, `test_hit_browser_cpu.py`, `test_hit_writers.py`, `test_hitsearch_cpu.py`, `test_io_readers.py`, `test_pipeline_cpu.py`, and `test_screening.py`) plus shared synthetic fixtures in `test/_helpers.py`. The suite dropped from 65 to 53 `test_*.py` files while keeping the exact test count unchanged (737 collected in the GPU environment plus 62 in the MCP environment, where `test_mcp_server_fixes` moved from `test_audit_bugfixes.py` into `test_mcp_server.py`).

Table 3 summarizes the verification runs executed on commit `5b5d633`.

| Suite / check | Environment | Result | Notes |
| :--- | :--- | :--- | :--- |
| Full GPU and CPU suite (`pytest --no-cov`) | `.pixi/envs/gpu` | 736 passed, 2 skipped | 3 third-party warnings (`blimpy`, `turbo_seti`, `erfa`); 0 `hyperseti` warnings |
| MCP server suite (`test/test_mcp_server.py`) | `.pixi/envs/mcp` | 61 passed, 1 skipped | Includes all 62 collected MCP tests |
| CPU-only collection (`sys.modules['cupy'] = None`) | `.pixi/envs/gpu` | 599 collected, exit 0 | Confirms `conftest.py::GPU_ONLY_MODULES` isolates every CuPy-dependent module |
| Architecture and parity guards | `test_cpu_only.py`, `test_config_v2.py` | Pass | Enforces import DAG, CuPy boundary, private imports, schema/skill/MCP parity |

*Table 3. Verification results on branch `dev-xmas26-p6` (`5b5d633`).*

During the initial four subpackage-split commits, Voyager 1 and L-band hit tables were also confirmed identical before and after file moves. In `test_classify.py`, the Voyager 1 assertion was relaxed from exactly 3 hits to 3–4 hits within one `VOYAGER_1_XBAND` component so the faint −67.7 kHz third harmonic detected at threshold 15.0 is accepted.

## 6. Breaking changes and limitations

Because this branch targets the unreleased 2.0.0 major release, backwards-compatibility shims were deliberately omitted for internal paths and dead code:

- Internal module paths moved as tabulated in `CHANGELOG.md`; callers importing from top-level `hyperseti` are unaffected.
- Console script entry points moved into `hyperseti.cli`, so existing editable installs must be reinstalled (`pip install -e .` or `pixi install`) before running `findET`, `tsdat`, `hsconvert`, `hyperseti_check_config`, or `hyperseti_convert_hitdb`.
- `hitsearch()` now returns an empty `pandas.DataFrame` instead of `None` on zero hits; callers testing `if hits is None:` should switch to `if hits.empty:` or `if len(hits) == 0:`.
- `cadence/hdbscan.py` scan midpoints shifted by `−0.5 * tsamp` (from `0.5 * n_time * tsamp` to `0.5 * (n_time - 1) * tsamp`) to match `f_end`, `cadence/seticore.py`, and `injection.py`.
- Unused and legacy helpers were removed without shims: `utils/filter.py::boxcar_filter` and `matched_filter_norm`, `processing/hitsearch/blanking.py::blank_hit` and `blank_hits`, legacy `hyperseti.io` config re-exports, the silent `merge_boxcar_trials` keyword swallow, `PlotAxes['f_mid_mhz']`, private telescope aliases, `singletons.py`, `io/load_config.py`, `_dummy_i32`, and `run_coverage_blc00.sh`.

Three modules remain above 1000 lines (`cadence/cluster.py` at 1360 lines, `processing/hitsearch/comb.py` at 1272 lines, and `injection.py` at 1119 lines). Each now has internal helper boundaries and single-domain cohesion, so further splitting was deferred to avoid scattering closely coupled numerical code. Before tagging 2.0.0, rebuild the Sphinx documentation (`docs/api.rst` and `docs/technotes/index.md`) to confirm clean autodoc rendering across all new subpackages.

## 7. Disclosure

This technical note was prepared with AI assistance under human direction, drawing directly on the commit history and file tree of `dev-xmas26-p6` (`6eb15f3`..`5b5d633`), `DESIGN_NOTES.md`, `CHANGELOG.md`, and pytest runs recorded on 29 December 2026.
