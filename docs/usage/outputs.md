# Output formats

`find_et` always returns the hits in memory, as the `hit_table` of a [`HitBrowser`](hit_browser.md). To
also write them to disk, give an output file name; its extension chooses one of four formats:

| Extension | Format | Use it for |
|---|---|---|
| `.csv` | CSV table | Quick inspection, or loading into other tools. |
| `.hitdb`, `.h5` (or any other) | [Hit database](hit_db.md) | Keeping hits with their pipeline config and a link to the input file. |
| `.dat` | turboSETI `.dat` | turboSETI and other tools that read its format. |
| `.hits` | seticore Cap'n Proto | seticore, seticore2 and bliss tools. |

```python
hit_browser = find_et(voyager_h5, config, gulp_size=2**18, filename_out='voyager.dat')
```

To override the extension, pass `filetype_out` as `'csv'`, `'hitdb'`, `'dat'` or `'hits'`. Two further options
write files next to the output: `log_output=True` writes the log to `<output>.log`, and `log_config=True`
writes the pipeline config to `<output>.yaml`, which you can load again with
[`load_config`](config.md#yaml-config).

To convert a CSV file or hit database that you have already written, use
[`hsconvert`](cli.md#hsconvert) from the command line, or call `write_dat` and `write_hits_capnp` from
`hyperseti.io.hit_writers` in Python. Both need the input data file as well as the hits, because the two
formats hold observation metadata, such as the source coordinates, that the hit table does not.

## CSV and hit database

The CSV file holds the hit table exactly as `find_et` returns it, with every column described in
[hit table columns](../pipeline/hitsearch.md#hit-table-columns). The hit database holds the same table,
plus the pipeline config and the path of the input file, so that `HitDatabase.browse_obs()` can reload the
data later. Note that `find_et` opens a hit database in mode `'w'`, which overwrites an existing file; the
[hit database](hit_db.md) page shows how to collect several observations in one file.

## turboSETI .dat files

A `.dat` file is a text file with a header and one line per hit, in the format that turboSETI writes. The
header gives the file name, source name, start time (MJD), coordinates, time and frequency resolution,
maximum drift rate and observation length. `find_et` takes the maximum drift rate from
`config['dedoppler']['max_dd']`. Each hit line has 12 columns, which hyperseti fills as follows:

| Column | Value |
|---|---|
| `Top_Hit_#` | Hit number, counting from 1 in S/N order. |
| `Drift_Rate`, `SNR` | `drift_rate` (Hz/s) and `snr`. |
| `Uncorrected_Frequency` | `f_start` (MHz), the frequency at the first time step. |
| `Corrected_Frequency` | The same as `Uncorrected_Frequency`: no barycentric correction is applied, as in turboSETI, seticore and bliss. |
| `Index` | Channel index within the coarse channel. |
| `freq_start`, `freq_end` | Lowest and highest frequency (MHz) along the drift path. |
| `SEFD`, `SEFD_freq` | Always 0, as in turboSETI, seticore and bliss. |
| `Coarse_Channel_Number` | Coarse channel of the hit. |
| `Full_number_of_hits` | Number of hits in the same coarse channel. |

The coarse channel columns need the number of fine channels per coarse channel (see
[DC spike removal](../pipeline/preprocessing.md#dc-spike-removal)); if hyperseti cannot determine it, every hit
is put in coarse channel 0. With `hsconvert --extra-columns`, two more columns follow, as seticore2 writes:
`BlkSK` (from `blk_sk`) and `SK` (from `hit_sk`). They are off by default, because turboSETI tools expect
exactly 12 columns.

## seticore .hits files

A `.hits` file holds one [Cap'n Proto](https://capnproto.org) `Hit` message per hit, written back to back
as seticore does, so that seticore, seticore2 and bliss tools can read it. Writing one needs the optional
`pycapnp` package (`pip install pycapnp`). Each message has two parts:

* `signal`: the frequency, drift rate, S/N, power, coarse channel, index within the coarse channel, beam and number of time steps. `driftSteps` uses seticore's convention: the channels drifted over N − 1 time steps, where N is the number of time steps rounded up to a power of two.
* `filterbank`: a 'stamp' of the raw (un-normalized) input data around the hit, covering the drift path plus 40 channels either side (`stamp_margin`), cut off at the coarse channel edges, with the metadata needed to place it in frequency and time.

`incoherentPower` is always 0, because it applies only to the beamformer output of multibeam instruments.
To read a `.hits` file back into Python, use `hyperseti.io.hit_writers.read_hits_capnp(filename)`, which
returns a list of dicts.
