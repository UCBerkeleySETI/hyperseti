# Command-line tools

Hyperseti installs four command-line tools. `findET` runs GPU searches on one file, many files (a survey) or
an ON-OFF cadence (requires CUDA/CuPy to run a search; `--help` and `--version` work on CPU). `hsconvert`
converts a hit table to the turboSETI, seticore or hyperseti stamps formats on CPU without CuPy,
`hyperseti_check_config` validates a pipeline config and shows its defaults, and `tsdat` is an older
converter that `hsconvert` replaces.

## findET

`findET` runs [`find_et`](quickstart.md) on its input files, using a built-in preset (`standard`,
`cadence`, `gbt`, `wideband`) or a [YAML config](config.md#yaml-config-example). Options a YAML file leaves out take
the [defaults](config.md#defaults-full-canonical-schema) (the `standard` preset), and command-line overrides such as `--max-dd`
win over both.

```bash
# One file, standard preset: writes <input stem>.hitdb
findET single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5

# Another preset, with drift-rate and S/N overrides, writing a turboSETI .dat file
findET obs.h5 --preset wideband --max-dd 5.0 --threshold 15 -o obs.dat

# Survey: many files on two GPUs with a YAML config, every file's hits appended to one
# hit database, plus one CSV per input in per_file/
findET data/*.h5 -c config.yaml -g 0,1 -o survey.hitdb --out-dir per_file

# Cadence (cadence preset by default): search an ABACAD cadence, then find events seen
# only in the ON scans
findET A1.h5 B.h5 A2.h5 C.h5 A3.h5 D.h5 --cadence ABACAD --events-out events.csv
```

With one input, the output type comes from `--output-type` or the extension: `.csv`, `.dat`, `.hits`,
`.stamps.h5`, or otherwise a hit database. With several inputs, or `--cadence`, the hits go into one hit
database (one observation per input file, named by its basename). Hit databases are opened in append mode,
so a database can collect several runs; an observation that is already there is replaced, unless
`--no-overwrite-obs` is given.

The options are:

| Option | Default | Description |
|---|---|---|
| `input_path` | - | Input file(s) (HDF5 or sigproc filterbank), in time order for `--cadence`. |
| `--config`, `-c` | - | YAML pipeline config file, or a preset name. Missing options take the defaults. |
| `--preset` | `standard` (`cadence` with `--cadence`) | Built-in preset (`standard`, `cadence`, `gbt`, `wideband`) used when `-c` is omitted. |
| `--set KEY=VALUE` | - | Set any config option by dotted key, e.g. `--set dedoppler.plan=optimal` (repeatable; VALUE is YAML). Applied after the other overrides. |
| `--max-dd`, `--min-dd` | config | Drift-rate range (Hz/s). |
| `--threshold`, `--snr` | config | S/N threshold. |
| `--kernel` | config | `dedoppler` or `ddsk`. |
| `--plan` | config | `stepped` or `optimal`. |
| `--n-boxcar` | config | Boxcar trials 2^0 .. 2^(n-1) channels. |
| `--smearing-corr`, `--no-smearing-corr` | config | Turn the smearing correction on or off (it is on by default). |
| `--screening` | - | Screening rule set: a bundled name (e.g. `gbt_seticore2`, `multibeam`) or a YAML path. |
| `--screening-drop` | off | Drop screened hits instead of flagging them. |
| `--gulp_exponent`, `-z` | auto | Gulp size as a power of two: `-z 18` processes 2^18 = 262 144 channels at a time. By default, a quarter of a coarse channel, at most 2^18. |
| `--n-overlap` | `auto` | Channels of overlap between gulps (`pipeline.n_overlap`; see [defaults](config.md#defaults-full-canonical-schema)). |
| `--gpu_id`, `-g` | `0` | GPU, or a comma-separated list (`0,1`) to run one worker per GPU: over gulps for one file, over files for several. |
| `--no-prefetch` | off | Don't read the next gulp while the GPU searches the current one. |
| `--output`, `-o`, `--output_csv_path` | `<input stem>.hitdb`, or `hits.hitdb` for several inputs | Output file. The extension sets the [format](outputs.md) unless `-t` is given. |
| `--output-type`, `-t` | from extension | `csv`, `dat`, `hits`, `stamps` or `hitdb`. |
| `--out-dir` | - | With several inputs, also write one file per input here. |
| `--per-file-type` | `csv` | Type of those per-input files: `csv`, `dat` or `hits`. |
| `--no-overwrite-obs` | off | Fail instead of replacing an observation already in the hit database. |
| `--cadence` | - | Cadence pattern, e.g. `ABACAD` (ON = first letter). Runs a cadence search. |
| `--cadence-method` | `seticore` | Event search method: `seticore` or `hdbscan` (see [cadence search](cadence.md)). |
| `--off-threshold` | ON threshold | S/N threshold for OFF scans; lower makes the OFF veto stricter. |
| `--events-out` | `events.csv` | CSV file for the events table. |
| `--group_level`, `-l` | `info` | Log level for all loggers: `debug`, `info` or `warning`. |
| `--debug_list`, `-d` | - | Names of loggers to set to `debug`, e.g. `hyperseti.hits hyperseti.normalize`. Put this option last, because it takes a list. |
| `--logfile`, `-L` | - | Also write the log to this file (single-file searches). |
| `--quiet`, `-q` | off | Hide progress output; print only warnings and the summary. |
| `--version`, `-v` | - | Print the hyperseti version and exit. |

`findET` prints the first hits (one file), a per-file summary (several files) or the number of events
(cadence) when it finishes. From Python, `hyperseti.findET.run(args)` runs the same command and returns
the hit table, summary or events table.

## hsconvert

`hsconvert` converts a hyperseti hit table, either a CSV file or a [hit database](hit_db.md), into a
turboSETI `.dat` file, a seticore-compatible `.hits` file, or a hyperseti stamps file of per-hit cutouts.
All need data or metadata from the input data file, such as the source name and coordinates, so you must
also give the file that the hits came from:

```bash
hsconvert voyager_hits.csv --input single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5 --to dat
hsconvert survey.hitdb --input obs.h5 --to hits --obs-id obs.h5 -o obs.hits
hsconvert voyager_hits.csv --input obs.h5 --to stamps --padding 64 --normalized
```

The options are:

| Option | Default | Description |
|---|---|---|
| `hits_file` | - | Hit table to convert: `.csv`, or a `.hitdb`/`.h5` hit database. |
| `--input`, `-i` | - | Data file the hits were found in (`.h5` or `.fil`). Required. |
| `--to`, `-t` | - | Output format: `dat`, `hits` or `stamps`. Required. |
| `--output`, `-o` | `<input>.<to>` (`<input>.stamps.h5` for stamps) | Output file name. |
| `--obs-id` | - | Observation to convert, when the hit database holds more than one. |
| `--max-drift-rate` | largest \|drift rate\| in the table | `.dat` only: maximum drift rate (Hz/s) written in the header. |
| `--extra-columns` | off | `.dat` only: add the seticore2 `BlkSK` and `SK` columns. |
| `--no-barycentric` | off | `.dat` only: write `Corrected_Frequency` equal to the uncorrected frequency. |
| `--stamp-margin` | `40` | `.hits` only: channels kept either side of each hit's drift path. |
| `--no-data` | off | `.hits` only: leave out the filterbank data around each hit. |
| `--padding` | `40` | stamps only: channels kept either side of the signal. |
| `--normalized` | off | stamps only: store S/N-normalised cutouts instead of raw power. |

Writing `.hits` files needs the optional `pycapnp` package (`pip install pycapnp`). The
[output formats](outputs.md) page describes all the formats.

## hyperseti_check_config

`hyperseti_check_config` validates a [pipeline config](config.md) against the
[schema](config.md#validation-and-schema) and prints it with every default filled in, so you can see exactly
what `find_et` will use before starting a long search. It needs no GPU.

```
hyperseti_check_config                        # the standard preset
hyperseti_check_config my_config.yaml         # validate a YAML file
hyperseti_check_config --preset wideband --max-dd 4 --changed-only
hyperseti_check_config my_config.yaml --yaml > full_config.yaml
hyperseti_check_config --set dedoppler.plan=optimal --explain dedoppler.plan
hyperseti_check_config --preset cadence --template > cadence.yaml
```

| Option | Description |
|---|---|
| `config` | YAML file or preset name (default: the `--preset` preset). |
| `--preset` | Preset used when no config is given (default `standard`). |
| `--set KEY=VALUE` | Set any option by dotted key (repeatable), as for `findET`. |
| `--max-dd`, `--min-dd`, `--threshold`, `--kernel`, `--plan`, `--n-boxcar`, `--smearing-corr` | Overrides, as for `findET`. |
| `--changed-only`, `-c` | Show only values that differ from the defaults. |
| `--all`, `-a` | Show every option. By default a disabled step shows `enabled: false` and only its changed options, and an unused method block is folded to one line. |
| `--explain KEY`, `-e KEY` | Describe one option (type, allowed values, default, current value, presets that change it) or one step (its options and methods). |
| `--yaml` | Print the resolved config as plain YAML, for piping or saving. |
| `--template` | Print the resolved config as commented YAML (each option's allowed values and description), as a starting point for a config file. |
| `--color`, `--no-color` | Force colour on or off. Colour is on only for a terminal, and off if `NO_COLOR` is set. |

A valid config prints `✓ VALID`, a one-line `flow:` summary of the steps that will run, each setting with its
allowed values, `*` marking values that differ from the defaults, a note for each deprecated key it migrated,
and a warning for each setting that has no effect. An invalid one prints `✗ INVALID` with every problem
(unknown keys, wrong types, out-of-range values, bad combinations) on standard error and exits with status 1,
so it can gate a batch job. Settings that depend on the data (`gulp_size`, `bandpass.window_size`,
`min_fdistance`, ...) show as `auto`: `find_et` resolves them once it has opened the input file and records
them with the results.

## hyperseti_convert_hitdb

`hyperseti_convert_hitdb` copies every observation of a [hit database](hit_db.md) into another, keeping the
hit tables and all their metadata. Its main use is converting an HDF5 hit database (from hyperseti 1.x) to
the Parquet layout. It needs no GPU.

```bash
hyperseti_convert_hitdb old.hitdb survey.hitdb               # HDF5 -> Parquet
hyperseti_convert_hitdb survey.hitdb copy.h5 --format auto   # Parquet -> HDF5 (from the .h5 name)
```

| Option | Description |
|---|---|
| `src` | Source hit database (an HDF5 file or a Parquet directory). |
| `dst` | Destination hit database, created if missing. |
| `--format` | Layout of a new destination: `parquet` (default), `hdf5`, or `auto` (HDF5 for `.h5` / `.hdf5` names). |
| `--overwrite-obs` | Replace observations the destination already holds (otherwise it stops with an error). |

## tsdat

`tsdat` is the original converter from a hyperseti CSV file to a turboSETI `.dat` file. It now uses the same
writer as `hsconvert --to dat`; use `hsconvert` for new work.

```bash
tsdat voyager_hits.csv single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5 -o ./
```

`-M` (maximum drift rate, Hz/s) and `-l` (observation length, s) are optional: by default they come from
the hit table and the data file. `--no-barycentric` writes `Corrected_Frequency` equal to the uncorrected
frequency. The output is written to the `-o` directory, named after the HDF5 file with a `.dat` extension.
