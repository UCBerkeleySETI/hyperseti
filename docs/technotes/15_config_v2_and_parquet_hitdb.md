# Configuration v2 and Parquet hit databases

**pipeline-ordered configuration (schema v2) and Parquet hit databases**

*Note ID: TN-15 · Published: 21 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

By `hyperseti` 1.2, configuration keys had grown organically across scattered sections (`output.telescope`, `screening.telescope`, `dc_spike.nfpc`, and `blank_edges.nfpc` duplicated the same metadata), silent typos were ignored, and multi-observation HDF5 hit databases suffered slow cross-survey scans. `hyperseti` 2.0.0 rebuilt both interfaces around a validated, pipeline-ordered YAML schema (`hyperseti/config_schema.yml`) and a directory-based Apache Parquet hit database (`hyperseti/io/hit_db.py`). This note records the design decisions, migration rules, and measured storage benchmarks for developers and pipeline operators.

## 2. Schema-validated, pipeline-ordered configuration

The v2 configuration (`config_schema.yml`, `hyperseti/config.py`) organizes sections in exact execution order: `pipeline`, `observation`, `preprocess`, `dedoppler`, `hitsearch`, `screening`, and `output`. Five rules keep the layout self-documenting and safe against silent misconfiguration:

1. Single source of truth for observation metadata: `observation.telescope` and `observation.nfpc` replace the four duplicate keys; `nfpc` now also governs gulp layout, and conflicting legacy copies raise an explicit error.
2. Uniform step blocks: every optional stage carries an `enabled` flag, and every stage with selectable algorithms (such as `preprocess.flagging` and `preprocess.normalize.bandpass`) carries a `method` key paired with one options block per method so unused options are never silently read.
3. Explicit `'auto'` sentinels: data-derived defaults use the string `'auto'` rather than `null` (`null` remains accepted on input).
4. Fail-fast validation and tooling: `merge_config()` expands presets, migrates legacy v1 keys with a single `DeprecationWarning` naming each replacement, and validates types, ranges, and allowed keys in one `ValueError`. The CLI tool `hyperseti_check_config` inspects effective configs, flags inert options (`config_warnings()`), explains any dotted key (`--explain KEY`), and writes commented templates (`--template`).
5. Golden-test invariance: 19 configs covering every preset and moved key were verified to produce bit-identical hit tables before and after restructuring on both Voyager 1 and `setigen` frames (38 runs; permanent regression suite in `test/test_config_v2_pipeline.py`).

## 3. Partitioned Parquet hit databases

`findET -o survey.hitdb` and `find_et(..., filename_out='x.hitdb')` now write a directory containing a YAML manifest (`_hitdb.yaml`) and one Hive-partitioned Parquet file per observation (`obs_id=<URI-encoded obs_id>/hits.parquet`). Arrow field metadata preserves column units and descriptions, while file metadata stores pipeline provenance and config. Each observation is written to a temporary file and atomically renamed so concurrent readers never observe partial writes.

Because the layout follows standard Hive partitioning, external tools (`pandas`, `pyarrow`, DuckDB, Polars, and R) can query an entire survey directly without importing `hyperseti`, automatically exposing `obs_id` as a column. Table 1 compares Parquet against the legacy HDF5 backend (which remains supported for `.h5`/`.hdf5` paths and existing databases, with lossless conversion via `hyperseti_convert_hitdb`).

| Synthetic survey benchmark (32 columns) | HDF5 (legacy `.hitdb`) | Parquet (default `.hitdb`) | Ratio |
| :--- | :---: | :---: | :---: |
| 2000 obs × 200 structured hits: full read time (s) | 15.0 | 1.5 | $10\times$ faster |
| 2000 obs × 200 structured hits: disk size (MB) | 244 | 104 | $2.3\times$ smaller |
| 200 obs × 20 000 random hits: disk size | Baseline | ~20% larger | Compressibility limit |

*Table 1. Hit-database read speed and storage footprint comparing legacy HDF5 against partitioned Parquet (`design/hyperseti_2.0.0_pr.md`).*

## 4. Limitations and deferred items

Changing `.hitdb` from a single file to a directory is a breaking filesystem change (`shutil.rmtree` is needed instead of `os.remove`), which drove the major version bump to 2.0.0 alongside the new `pyarrow>=14` dependency. Storing spectrogram stamps inside the hit database (`hit_database.include_stamps`) remains deferred (not yet implemented).

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on `design/hyperseti_config_v2_plan.md`, `design/hyperseti_2.0.0_pr.md`, and commits `c2f8d55`, `02b6b90`, `ccb9503`, and `21bd4ec`.
