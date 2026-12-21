# Output formats

`find_et` always returns the hits in memory, as the `hit_table` of a [`HitBrowser`](hit_browser.md). To
also write them to disk, give an output file name; its extension chooses one of five formats:

| Extension | Format | Use it for |
|---|---|---|
| `.csv` | CSV table | Quick inspection, or loading into other tools. |
| `.hitdb` (or any other) | [Hit database](hit_db.md), Parquet (a directory); `.h5` / `.hdf5` names, or an existing HDF5 database, use the HDF5 layout | Keeping hits with their pipeline config and a link to the input file. |
| `.dat` | turboSETI `.dat` | turboSETI and other tools that read its format. |
| `.hits` | seticore Cap'n Proto | seticore, seticore2 and bliss tools. |
| `.stamps.h5` | Hyperseti stamps | Per-hit filterbank cutouts and hit table in one HDF5 file. |

```python
hit_browser = find_et(voyager_h5, config, gulp_size=2**18, filename_out='voyager.dat')
```

To override the extension, pass `filetype_out` as `'csv'`, `'hitdb'`, `'dat'`, `'hits'`, or `'stamps'`. Two further options
write files next to the output: `log_output=True` writes the log to `<output>.log`, and `log_config=True`
writes the pipeline config to `<output>.yaml`, which you can load again with
[`load_config`](config.md#yaml-config-example).

To convert a CSV file or hit database that you have already written, use
[`hsconvert`](cli.md#hsconvert) from the command line, or call `write_dat` and `write_hits_capnp` from
`hyperseti.io.hit_writers` in Python. Both need the input data file as well as the hits, because the two
formats hold observation metadata, such as the source coordinates, that the hit table does not.

## CSV and hit database

The CSV file holds the hit table exactly as `find_et` returns it, with every column described in
[hit table columns](../pipeline/hitsearch.md#hit-table-columns). The hit database holds the same table,
plus the pipeline config and the path of the input file, so that `HitDatabase.browse_obs()` can reload the
data later. `find_et` opens a hit database in append mode: each search adds one observation (named by
`obs_id`, default the input file's basename) and keeps the others, so one database can collect a survey. See the
[hit database](hit_db.md) page.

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
| `Corrected_Frequency` | `f_start` corrected to the solar system barycentre (see [below](#barycentric-correction)). If the file has no source position or its telescope is unknown, the same as `Uncorrected_Frequency`, as in turboSETI, seticore and bliss, and hyperseti logs one warning. |
| `Index` | Channel index within the coarse channel. |
| `freq_start`, `freq_end` | Lowest and highest frequency (MHz) the signal occupies: the drift path from the first to the last time step, widened by the signal's extent (`extent_lower`, `extent_upper`) where the hit table has it. Both are channel centres and are not barycentric corrected. |
| `SEFD`, `SEFD_freq` | Always 0, as in turboSETI, seticore and bliss. |
| `Coarse_Channel_Number` | Coarse channel of the hit. |
| `Full_number_of_hits` | Number of hits in the same coarse channel. |

The coarse channel columns need the number of fine channels per coarse channel (see
[DC spike removal](../pipeline/preprocessing.md#dc-spike-removal)); if hyperseti cannot determine it, every hit
is put in coarse channel 0. With `hsconvert --extra-columns`, two more columns follow, as seticore2 writes:
`BlkSK` (from `blk_sk`) and `SK` (from `hit_sk`). They are off by default, because turboSETI tools expect
exactly 12 columns. Note that seticore2 writes a different start frequency in `freq_start`, so tools that
recognise seticore2 files by their `BlkSK` column may misread `freq_start` in these files.

The older `tsdat` command writes `.dat` files with the same function, `write_dat`, so its output matches
`hsconvert`. Its `-M` and `-l` options are now optional, and `--no-barycentric` leaves
`Corrected_Frequency` uncorrected.

### Barycentric correction

The telescope moves relative to the solar system barycentre, by up to about 30 km/s from Earth's orbit and
0.46 km/s from its rotation, which shifts every frequency by up to 1 part in 10⁴. `Corrected_Frequency` gives
the frequency that an observer at rest at the barycentre would measure, so that hits from different days can
be compared. Hyperseti computes it with astropy, in `hyperseti.barycentric`, from the source position
(`src_raj`, `src_dej`), the telescope (`telescope_id`) and the time at the middle of the observation:

```
f_bary = f_topo / (1 + v_corr / c)  ≈  f_topo (1 − v_corr / c)
```

Here `v_corr` is astropy's `SkyCoord.radial_velocity_correction('barycentric', ...)`, which is positive
when the telescope moves towards the source. The source then appears blueshifted, so the barycentric
frequency is lower than the topocentric one. Hyperseti uses the exact quotient, because the first-order form
is off by (v/c)² ≈ 10⁻⁸, about 14 Hz at 1.4 GHz. The calculation never uses the network. It uses the IERS
tables and planetary ephemeris bundled with astropy, which are accurate to better than 0.1 m/s here.

Hyperseti knows the positions of the real sites among the sigproc telescope IDs: Arecibo, Ooty, Nançay,
Parkes, Jodrell Bank, GBT, GMRT, Effelsberg, ATA, SRT, LOFAR (core), VLA and MeerKAT. To apply the
correction elsewhere:

```python
from hyperseti.barycentric import barycentric_velocity, barycentric_frequency
v = barycentric_velocity(data_array)              # or telescope='Parkes', sky_coord=..., obstime=...
f_bary = barycentric_frequency(hit_table['f_start'], v)
```

These functions raise `BarycentricUnavailable` if the source position or telescope is unknown. The
correction is computed once, at the middle of the observation. Within a typical observation it changes by up
to about 0.1 Hz/s per GHz of observing frequency, mostly from Earth's rotation. That change is part of the
measured drift rate, which is not corrected.

## seticore .hits files

A `.hits` file holds one [Cap'n Proto](https://capnproto.org) `Hit` message per hit, written back to back
as seticore does, so that seticore, seticore2 and bliss tools can read it. Writing one needs the optional
`pycapnp` package (`pip install pycapnp`). Each message has two parts:

* `signal`: the frequency, drift rate, S/N, power, coarse channel, index within the coarse channel, beam and number of time steps. `driftSteps` uses seticore's convention: the channels drifted over N − 1 time steps, where N is the number of time steps rounded up to a power of two.
* `filterbank`: a 'stamp' of the raw (un-normalized) input data around the hit, covering the drift path plus 40 channels either side (`stamp_margin`), cut off at the coarse channel edges, with the metadata needed to place it in frequency and time.

`power` is the hit's mean power above the bandpass level per time step, in the input data's units:
`snr × scale / sqrt(N_time)`, where `scale` is the noise level that normalisation divided by. For a hit
found with a boxcar of width w, this is the power summed over the w channels, divided by √w.
`incoherentPower` is the same quantity summed over every beam in the input file, along the hit's drift path:

```
incoherentPower = Σ_b (1/N_t) Σ_t (1/√w) Σ_k [ raw(t, b, c(t) + k) − L_b ]
```

Here `c(t)` is the drift path in the dedoppler convention, `k` runs over the boxcar, and `L_b` is the median
of beam b's raw data within `stamp_margin` channels of the path, leaving out the signal itself. For
single-beam data, `incoherentPower` equals `power`. If the hit table already has an `incoherent_power`
column, the writer uses it. You can also compute the values with
`hyperseti.io.hit_writers.incoherent_power(hits, data)`.
To read a `.hits` file back into Python, use `hyperseti.io.hit_writers.read_hits_capnp(filename)`, which
returns a list of dicts.

## Stamps

A stamps file keeps the data around each hit, so that you can plot hits or analyse them again without the
input file. seticore also writes `.stamps` files, but they hold the raw complex voltages from every antenna,
so that hits can be beamformed again. Hyperseti searches filterbank (power) data, which has no voltages, so
it cannot write that format. Instead, `write_stamps` writes one HDF5 file holding, for each hit, the
filterbank cutout (time, beam, frequency) around the hit, along with the hit table row:

```python
from hyperseti.io import write_stamps, read_stamps
write_stamps(hit_table, 'voyager.h5', 'voyager.stamps.h5', padding=40, normalized=False)
for data_array, hit in read_stamps('voyager.stamps.h5'):
    print(hit['f_start'], data_array.shape, data_array.frequency.start)
```

Each cutout covers the channels the signal occupies, as for `freq_start` and `freq_end` in `.dat` files,
plus `padding` channels on either side, for every beam (or only the hit's beam, with `all_beams=False`).
Cutouts are clipped at the band edges, and the file records how many channels were lost on each side.
With `normalized=True`, the cutouts are normalised with the per-gulp statistics that the pipeline stores in
the hit table (`b{beam}_gulp_mean`, `_std` and `_poly_c*`), as `HitBrowser.extract_hit` does. Where those
columns are missing, hyperseti uses the median and MAD of the cutout itself. `read_stamps` returns a list of
`(DataArray, hit)` pairs, with the time, beam and frequency axes restored.

The file layout is:

| Path | Contents |
|---|---|
| `/` (attributes) | `format` (`'hyperseti-stamps'`), `version`, source file and name, `telescope_id`, `tstart` (MJD), `tsamp` (s), `fch1` and `foff` (MHz), the input shape, `ra_deg` and `dec_deg` (if known), `padding`, `normalized`. |
| `/hits/<column>` | The hit table, one dataset per column; row i belongs to stamp i. |
| `/stamps/<i:06d>` | The cutout (float32, time × beam × channel, compressed), with attributes `hit_row`, `chan_start` (absolute channel of the first column), `fch1`, `foff`, `beam_start`, `n_clip_lower`, `n_clip_upper` and `normalization`. |
