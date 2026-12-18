# Command-line tools

Hyperseti installs three command-line tools. `findET` runs a GPU search on one file (requires CUDA/CuPy to run a search; `--help` and `--version` work on CPU), `hsconvert` converts a hit
table to the turboSETI or seticore file formats on CPU without CuPy, and `tsdat` is an older converter that `hsconvert` replaces.
For anything beyond a single file, such as a cadence or a survey, use the Python interface instead.

## findET

`findET` runs [`find_et`](quickstart.md) on one input file, using a built-in preset (`standard`, `cadence`, `gbt`, `wideband`) or a [YAML config file](config.md#yaml-config):

```bash
# Run with built-in defaults (no YAML file needed)
findET single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5

# Override preset, drift rate, S/N threshold, and output format
findET obs.h5 --preset wideband --max-dd 5.0 --threshold 15 -o voyager_hits.hitdb

# Or pass a custom YAML file
findET obs.h5 -c config.yaml -z 18 -o voyager_hits.csv
```

The options are:

| Option | Default | Description |
|---|---|---|
| `input_path` | - | Input file (HDF5 or sigproc filterbank). |
| `--config`, `-c` | `None` | Optional YAML pipeline config file (or preset name). |
| `--preset` | `standard` | Built-in preset (`standard`, `cadence`, `gbt`, `wideband`) used when `-c` is omitted. |
| `--max-dd` | preset value | Override maximum drift rate (Hz/s). |
| `--threshold`, `--snr` | preset value | Override S/N detection threshold. |
| `--plan` | preset value | Override dedoppler plan (`stepped` or `optimal`). |
| `--n-boxcar` | preset value | Override number of boxcar width trials (`2^0 .. 2^(n-1)`). |
| `--screening` | `None` | Apply a screening rule set (e.g. `gbt_seticore2` or YAML path). |
| `--gulp_exponent`, `-z` | `auto` | Gulp size as a power of two (e.g. `-z 18` -> 2^18 = 262 144 channels). |
| `--output`, `-o`, `--output_csv_path` | `./hits.csv` | Output file. The extension sets the [format](outputs.md): `.csv`, `.dat`, `.hits`, or `.hitdb`/`.h5`. |
| `--gpu_id`, `-g` | `0` | GPU device to use. |
| `--group_level`, `-l` | `info` | Log level for all loggers: `debug`, `info` or `warning`. |
| `--debug_list`, `-d` | - | Names of loggers to set to `debug`, e.g. `hyperseti.hits hyperseti.normalize`. Put this option last, because it takes a list. |
| `--logfile`, `-L` | `None` | Optional log file path to write to. |
| `--quiet`, `-q` | off | Suppress progress output and final hit table printout. |
| `--version`, `-v` | - | Print the hyperseti version and exit. |

Unless `--quiet` is passed, `findET` prints the hit table when it finishes.

## hsconvert

`hsconvert` converts a hyperseti hit table, either a CSV file or a [hit database](hit_db.md), into a
turboSETI `.dat` file or a seticore-compatible `.hits` file. Both formats need metadata from the input data
file, such as the source name and coordinates, so you must also give the file that the hits came from:

```bash
hsconvert voyager_hits.csv --input single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5 --to dat
hsconvert survey.hitdb --input obs.h5 --to hits --obs-id obs.h5 -o obs.hits
```

The options are:

| Option | Default | Description |
|---|---|---|
| `hits_file` | - | Hit table to convert: `.csv`, or a `.hitdb`/`.h5` hit database. |
| `--input`, `-i` | - | Data file the hits were found in (`.h5` or `.fil`). Required. |
| `--to`, `-t` | - | Output format, `dat` or `hits`. Required. |
| `--output`, `-o` | `<input>.<to>` | Output file name. |
| `--obs-id` | - | Observation to convert, when the hit database holds more than one. |
| `--max-drift-rate` | largest \|drift rate\| in the table | `.dat` only: maximum drift rate (Hz/s) written in the header. |
| `--extra-columns` | off | `.dat` only: add the seticore2 `BlkSK` and `SK` columns. |
| `--stamp-margin` | `40` | `.hits` only: channels kept either side of each hit's drift path. |
| `--no-data` | off | `.hits` only: leave out the filterbank data around each hit. |

Writing `.hits` files needs the optional `pycapnp` package (`pip install pycapnp`). The
[output formats](outputs.md) page describes both formats.

## tsdat

`tsdat` is the original converter from a hyperseti CSV file to a turboSETI `.dat` file. It needs the
`blimpy` package, which hyperseti does not install, and it writes less information than `hsconvert`:
every hit gets coarse channel 0 and a hit count of 0. Use `hsconvert --to dat` for new work.

```bash
tsdat voyager_hits.csv single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5 -M 10 -l 292 -o ./
```

Here `-M` is the maximum drift rate (Hz/s) and `-l` is the observation length (s), both required. The
output is written to the `-o` directory, named after the HDF5 file with a `.dat` extension.
