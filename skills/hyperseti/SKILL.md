---
name: hyperseti
description: Search radio spectrometer data (filterbank .fil or HDF5 .h5, e.g. Breakthrough Listen / Green Bank / Parkes) for narrowband drifting signals (technosignatures, SETI) with the hyperseti Python package, and inspect, screen, plot or convert the resulting hit tables. Use when the user mentions hyperseti, findET, find_et, dedoppler or drift-rate searches, hit databases (.hitdb), turboSETI .dat or seticore .hits output, ON/OFF (ABACAD) cadence searches, or narrowband RFI screening.
---

# hyperseti

hyperseti finds narrowband signals that drift in frequency (Doppler drift, Hz/s) in
dynamic spectra. The search needs an NVIDIA GPU with CuPy. Everything that happens after
the search (loading data, reading hits, screening, cadence event search, plotting,
format conversion) also works on a CPU.

## First checks

1. Is CuPy available? `python -c "import hyperseti; print(hyperseti.HAS_CUPY)"`.
   If it prints `False`, do not call `find_et`, `findET`, `find_et_batch`,
   `find_et_cadence`, or `injection_recovery`: they raise `ImportError`. Offer the CPU
   workflows below, or install a CuPy extra (`pip install "hyperseti[cuda12]"`).
2. What is the data? `load_data(path)` reads the header without loading the spectra.
   Note the number of channels, `foff` (channel width), `tsamp`, number of time steps, and
   `nfpc` (fine channels per coarse channel).
3. Which preset fits? See the table below. When unsure, use `standard` for one file and
   `cadence` (or `gbt` for Green Bank) for ON/OFF cadences.

## Run a search (GPU)

```python
import hyperseti

# pipeline_config: a preset name, a YAML path, or a dict (missing keys take the defaults)
with hyperseti.find_et('obs.h5', 'standard', max_dd=4.0, threshold=20.0,
                       filename_out='obs.hitdb', verbose=False) as hb:
    print(hb.summary())                        # one-row summary
    hits = hb.hit_table                        # pandas DataFrame, sorted by snr
    print(hits[['f_start', 'drift_rate', 'snr', 'boxcar_size']].head(20))
```

- `find_et` returns a `HitBrowser`, which keeps the input file open: use `with`, or call
  `hb.close()`.
- Flat keyword overrides go straight to the config: `max_dd`, `min_dd`, `threshold`,
  `plan`, `kernel`, `n_boxcar`, `gulp_size`, `n_overlap`, `bandpass`, `screening`,
  `sk_flag`, `block_sk`, `blank_edges`, `noise`, `apply_smearing_corr`, `rest_frame`,
  `stamps`. An unknown name raises `ValueError`. Any other option can be set by dotted key
  with `set_values={'preprocess.flagging.sk.n_sigma_upper': 8}` (`--set KEY=VALUE` on the
  command line).
- The output type follows the extension of `filename_out`: `.csv`, `.dat` (turboSETI),
  `.hits` (seticore, needs pycapnp), `.stamps.h5`, and anything else (for example `.hitdb`)
  is a hit database that can hold several observations. It is a directory of Parquet
  files, one per observation, which pandas, DuckDB, or Polars can also read directly. A name
  ending in `.h5`, or an existing HDF5 database from hyperseti 1.x, uses the one-file HDF5
  layout; `hyperseti_convert_hitdb old.hitdb new.hitdb` converts one to Parquet.
- For several files use `hyperseti.find_et_batch(files, preset, filename_out='survey.hitdb')`.
  It returns one summary row per file.

Command line equivalent:

```bash
findET obs.h5 --preset standard --max-dd 4 --threshold 20 -o obs.hitdb
findET scan_*.h5 --preset gbt --cadence ABACAD -o cadence.hitdb --events-out events.csv
hyperseti_check_config --preset gbt --max-dd 4 --changed-only   # show and validate a config
hyperseti_check_config --explain dedoppler.plan                  # what an option means
hyperseti_check_config --preset cadence --template > my.yaml     # commented starter config
```

## Presets

| Preset | Use for | Changes from `standard` |
|---|---|---|
| `standard` | single files, general use | none (moving-median bandpass, SK flagging, `jetsum` kernel, `max_dd` 10 Hz/s, threshold 20) |
| `cadence` | ON/OFF cadences | block SK on, `optimal` dedoppler plan |
| `gbt` | Green Bank cadences | `cadence` plus `gbt_seticore2` screening rules (flags, does not drop) |
| `wideband` | broadened signals | boxcar search on, 10 trials (boxcars up to 512 channels) |

For every option, its default, and what it does, read `references/config.md`.

## Choosing search parameters

- `max_dd` (Hz/s): the largest drift rate searched, in both directions. Earth-bound
  transmitters reach a few Hz/s at L-band; 4–10 Hz/s is usual. GPU memory and run time
  grow with it.
- `threshold`: S/N cut. 20 is the default; 10 finds more signals and more RFI.
- `n_boxcar` > 1 (`dedoppler.boxcar_search`) searches wider signals (boxcars of 1, 2, 4, ...
  channels). The smearing correction (on by default) already recovers the S/N of fast
  drifters, so only use boxcars for signals that are intrinsically wide.
- Out of GPU memory: lower `gulp_size` (a power of 2, for example `2**18`) or `max_dd`, or use `kernel: jetsum`. Fewer boxcar widths do not help.
- Never turn off the bandpass (`bandpass=None`) on real data unless the user asks: the
  coarse-channel edges then give hundreds of false hits.

## Read and filter hits (CPU)

```python
import hyperseti
from hyperseti.cli.convert import load_hit_table

hits = load_hit_table('obs.hitdb', obs_id=None)   # or a .csv; obs_id needed if the db holds several

with hyperseti.HitDatabase('survey.hitdb') as db:
    print(db.summary())                  # one row per observation
    print(db.list_obs())
    strong = db.query('snr > 30 and abs(drift_rate) > 0.05')
    with db.browse_obs('obs') as hb:     # needs the original data file at its stored path
        hb2 = hb.filter(min_snr=25, abs_min_drift=0.05)
        fig, ax = hb2.view_hit(0, plot='dual')   # waterfall + dedoppler stamp
```

Main hit-table columns: `f_start` (MHz), `drift_rate` (Hz/s), `snr`, `boxcar_size`
(channels), `channel_idx`, `beam_idx`, `ddsk`, `t_start` (MJD), `coarse_channel`. The full
list with units is in `references/hit-table.md`.

hyperseti's S/N is not the same as turboSETI or seticore S/N. Do not compare S/N values
across codes directly.

## Screen out RFI (CPU)

```python
from hyperseti import screen_hits, describe_flags
screened = screen_hits(hits, 'gbt_seticore2', telescope='GBT')   # adds screen_pass, screen_flags
print(screened['screen_pass'].value_counts())
print(describe_flags(int(screened['screen_flags'].iloc[0])))      # e.g. ['zero_drift', 'hit_sk']
```

Bundled rule sets are `gbt_seticore2` and `multibeam`. A path to your own YAML rules
file also works.

## Cadence (ON/OFF) search

```python
# GPU: search all scans, then find events present in ON scans and absent in OFF scans
res = hyperseti.find_et_cadence(sorted(files), 'gbt', pattern='ABACAD', method='seticore')
events, scans = res
print(res.summary())
res.view_event(0)
```

On CPU, if each scan already has a hit table, build `hyperseti.Scan` objects and call
`hyperseti.find_events(scans, method='seticore')` (or `'hdbscan'`, `'track'`). See
`examples/cadence_search.py`.

In bands with heavy interference use `method='track'`, which finds far more real signals there. Run it through
`find_et_cadence` or `CadenceResult.find_events`, which also check each event against the OFF scans' data
(`data_check`); `find_events` does not, and then most of its events are interference.

## Convert outputs (CPU)

```bash
hsconvert obs.hitdb -i obs.h5 --to dat      # turboSETI .dat; also --to hits | stamps
```

## Test data

`from hyperseti.test_data import voyager_h5` gives a Voyager 1 Green Bank file
(16 × 1 048 576, about 50 MB). It downloads the file on first import unless
`HYPERSETI_VOYAGER_DIR` points to a local copy. For a CPU-only demonstration without a
download, make synthetic data with `hyperseti.injection.make_background()` and
`inject_signals()`.

## Doing this through MCP

If the `hyperseti` MCP server is connected, prefer its tools (`hyperseti_status`,
`list_files`, `inspect_file`, `get_config`, `explain_config`, `run_search`,
`run_batch_search`, `read_hits`, `query_database`, `list_observations`,
`inspect_observation`, `manage_database`, `screen_hits`, `classify_hits`, `plot_hit`,
`plot_spectrum`, `plot_event`, `plot_summary`, `convert_hits`, `search_cadence`,
`find_cadence_events`) over writing Python.
