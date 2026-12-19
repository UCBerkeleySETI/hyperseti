# Pipeline config

The main search function, `find_et`, takes its configuration as a Python dict, a YAML file path, a preset
name (`'standard'`, `'cadence'`, `'gbt'`, `'wideband'`), or `None` (the `'standard'` preset). Every option has
one default, defined in `hyperseti.config.DEFAULT_CONFIG`, which is the `'standard'` preset, so a config only
needs the keys it changes. `merge_config()` fills in the rest; `find_et`, `GulpPipeline`, `findET` and the
survey functions all call it, and the resolved config is what `find_et` logs and stores in hit databases.

To start from a built-in preset and change individual settings, call `hyperseti.default_config()`:

```python
import hyperseti

config = hyperseti.default_config('wideband', max_dd=5.0, threshold=15.0)
```

```python
from hyperseti import find_et

hits = find_et('obs.h5')                                          # all defaults
hits = find_et('obs.h5', {'dedoppler': {'max_dd': 4.0}})          # change one option
hits = find_et('obs.h5', {'preprocess': {'sk_flag': False}})      # turn a default-on step off
```

The config has these sections, each a dict:

* `preprocess`: pre-processing (normalisation, flagging and blanking).
* `sk_flag`: options for spectral kurtosis flagging.
* `dedoppler`: the dedoppler search.
* `hitsearch`: searching for hits in dedoppler space.
* `pipeline`: boxcar trials, iterative blanking and gulp overlap.
* `screening` (optional): telescope-specific RFI rules applied to the final hit table.
* `output` (optional): options for the output files.

## Presets

| Preset | Changes from `standard` | Use |
|---|---|---|
| `standard` | - (this is `DEFAULT_CONFIG`) | Single observations. |
| `cadence` | `blk_sk: True`, `plan: 'optimal'` | Multi-scan cadences (the default for `find_et_cadence`, `run_cadence` and `findET --cadence`). |
| `gbt` | as `cadence`, plus `screening: {'rules': 'gbt_seticore2'}` | GBT cadences with seticore-style RFI screening. |
| `wideband` | `n_boxcar: 10` | Signals wider than a channel: boxcar trials up to 512 channels, combined with the smearing correction. |

The presets are defined as changes to the defaults in `hyperseti.config.PRESET_CHANGES`; `hyperseti.CONFIG_PRESETS`
holds the full config for each.

## Defaults

The defaults give a calibrated, low-false-positive narrowband search on Breakthrough Listen filterbank data
without tuning. Normalisation, SK flagging of the noise statistics, a moving-average bandpass and the
smearing correction are on; the DC spike is replaced when the channelisation is known, and 32 channels are
blanked at each coarse-channel edge. The DDSK kernel gives every hit a drift-path kurtosis for RFI
screening, the S/N threshold is 20, and hits are found in up to four blanking passes. On the Voyager 1
test file, turning bandpass flattening off gives about 450 false hits at the coarse-channel edges, and
turning the smearing correction off drops the carrier from S/N 1064 to 788 and misses one of the five
Voyager signals.

```python
DEFAULT_CONFIG = {
    'preprocess': {
        'dc_spike': 'auto',              # True / False / 'auto' (only when nfpc is known), or options dict
        'sk_flag': True,                 # SK flagging of channels excluded from noise statistics
        'normalize': True,               # Convert to S/N units
        'bandpass': 'moving_average',    # None / 'poly' / 'moving_average'
        'bandpass_n_points': 10000,
        'bandpass_window': None,
        'poly_fit': 0,                   # Polynomial degree when bandpass is 'poly'
        'noise': 'std',                  # 'std' or 'mad'
        'blank_edges': {'n_chan': 32},   # Channels to blank at each coarse-channel edge (int or dict)
        'blank_extrema': False,          # Blank samples brighter than this S/N
        'blk_sk': False,                 # Block SK / broadband detection columns
    },
    'sk_flag': {},
    'dedoppler': {
        'kernel': 'ddsk',                # 'dedoppler' or 'ddsk'
        'max_dd': 10.0,                  # Hz/s
        'min_dd': None,                  # Hz/s (default -max_dd)
        'apply_smearing_corr': True,
        'plan': 'stepped',               # 'stepped' or 'optimal'
    },
    'hitsearch': {
        'threshold': 20.0,
        'min_fdistance': None,           # None: channels spanned at max_dd
    },
    'pipeline': {
        'n_boxcar': 1,                   # Boxcar trials of width 2**0 .. 2**(n_boxcar - 1)
        'n_blank': 1,                    # Iterative blanking passes (blank_hits.n_blank wins)
        'merge_boxcar_trials': True,     # Merge hits at the same frequency found by several boxcars
        'blank_hits': {'n_blank': 4, 'padding': 16},   # 4 rounds of iterative hit blanking, or None
        'n_overlap': 'auto',             # Gulp overlap in channels, or 'auto'
    },
}
```

A config that sets `preprocess.poly_fit` without naming a `bandpass` keeps the polynomial bandpass, as older
configs expect.

## Preprocessing options

| Key | Default | Description |
|---|---|---|
| `dc_spike` | `'auto'` | Replace the DC bin at the centre of each coarse channel. `'auto'` does so when the fine channels per coarse channel are known (the `nfpc` header keyword or a known Breakthrough Listen channelisation) and skips it quietly otherwise. `True` (warns when unknown), `False`, or `{'n_chan': 1, 'n_avg': 4}`. |
| `sk_flag` | `True` | Spectral kurtosis flagging of channels left out of the noise statistics (it doesn't blank data). Options go in the top-level `sk_flag` dict. Both tails are flagged by default, so steady tones (low SK) are excluded from the statistics too. |
| `normalize` | `True` | Convert data to units of S/N. |
| `bandpass` | `'moving_average'` | `'moving_average'`: divide by a robust (outlier-clipped) moving average of the time-averaged spectrum, giving uniform noise where the gain varies. It may remove broadband signals of similar width to its window, which doesn't matter for a narrowband search. `'poly'` (or `None`): subtract a polynomial of degree `poly_fit`. |
| `poly_fit` | `0` | Polynomial degree for `'poly'` bandpass (0 = none). |
| `bandpass_n_points` | `10000` | Data points per moving-average window: window = `bandpass_n_points / N_time` channels, so the bandpass error is ~1% of the noise. |
| `bandpass_window` | `None` | Moving-average window in channels (overrides `bandpass_n_points`). |
| `noise` | `'std'` | `'std'` (mean / standard deviation) or `'mad'` (median / 1.4826 x median absolute deviation, robust to RFI). |
| `blk_sk` | `False` | Block spectral kurtosis and broadband RFI detection per subband (seticore2 method). `True`, or `{'n_chan_subband': 8192, 'n_dilate': 3, 'z_det': 5.0}`. Adds `blk_sk` and `in_bb_segment` hit columns. |
| `blank_edges` | `{'n_chan': 32}` | Zero N channels at each edge of every coarse channel: an int N, or `{'n_chan': N, 'mode': 'coarse'}` (`'coarse_only': True` also works). `0` turns it off. Edges are found by absolute channel index, so gulps inside a coarse channel are untouched; with unknown channelisation only the two outer edges of the file are blanked. `mode: 'gulp'` (or `'coarse_only': False`) gives the old behaviour (edges of every gulp). |
| `blank_extrema` | `False` | A threshold X, or `{'threshold': X}`: zero normalised values above X. |

## Dedoppler and hit search options

| Key | Default | Description |
|---|---|---|
| `dedoppler.kernel` | `'ddsk'` | `'ddsk'` also computes spectral kurtosis along every drift path (the `ddsk` hit column). |
| `dedoppler.max_dd`, `min_dd` | `10.0`, `None` | Drift-rate range in Hz/s; `min_dd` defaults to `-max_dd`. No hit lies outside the range. |
| `dedoppler.apply_smearing_corr` | `True` | Sum each drift row over the channels a signal sweeps in one time sample, recovering S/N lost to smearing. Combines with boxcar trials (see [dedoppler](../pipeline/dedoppler.md#boxcar-trials-and-the-smearing-correction)). |
| `dedoppler.plan` | `'stepped'` | `'stepped'` doubles the drift step every N_time trials (less memory); `'optimal'` searches every step. |
| `hitsearch.threshold` | `20.0` | S/N threshold. |
| `hitsearch.min_fdistance` | `None` | Minimum channel spacing between hits; `None` uses the channels spanned at `max_dd`. |
| `pipeline.n_boxcar` | `1` | Signal-width trials of 2^0 .. 2^(n-1) channels. Each trial is a filter pass over one dedoppler plane, not another dedoppler. |
| `pipeline.n_blank`, `blank_hits` | `1`, `{'n_blank': 4, 'padding': 16}` | Iterative blanking: search, blank the hits found, search again. Set `blank_hits: None` (or `n_blank=1`) to disable. |
| `pipeline.merge_boxcar_trials` | `True` | Keep the strongest of hits found at the same place in several boxcar trials. |
| `pipeline.n_overlap` | `'auto'` | Channels of overlap between gulps. See [gulps](#gulps-and-gpus). |

## Gulps and GPUs

`find_et` splits the band into gulps of `gulp_size` channels (default `'auto'`: `min(nfpc // 4, 2**18)` when `nfpc` is known, else `2**18`) and searches them one at a time.
Gulps never straddle a coarse channel, because bandpass removal needs the coarse channel's shape. Inside a
coarse channel, consecutive gulps overlap by `n_overlap` channels. The default, `'auto'`, is enough for any
signal within the drift range (plus the widest boxcar and smearing filter) to lie wholly inside one gulp.
Each hit is kept only by the gulp that holds the midpoint of its drift path, so signals that cross a gulp
edge are found once, at full S/N. With `n_overlap=0`, a signal crossing a gulp edge loses the part of its
path in the next gulp. Every gulp is full size (the last one in a coarse channel is shifted back to fit), so
GPU buffers are allocated once.

Other `find_et` arguments:

| Argument | Default | Description |
|---|---|---|
| `gulp_size` | `'auto'` | Channels per gulp (`min(nfpc // 4, 2**18)` when `nfpc` is known, else `2**18`). A value of at least one coarse channel is rounded down to whole coarse channels. |
| `n_overlap` | `'auto'` | Overrides `pipeline.n_overlap`. |
| `gpu_id` | `0` | A GPU, or a list (`[0, 1]` or `'0,1'`) to split the gulps between one worker process per GPU. The input must then be a file path, and scripts must start work under `if __name__ == '__main__':`, because workers are spawned. |
| `prefetch` | `True` | Read the next gulp from disk in a background thread while the GPU searches the current one. |
| `filename_out`, `filetype_out` | `None` | Output file, see [below](#output-formats). |
| `obs_id`, `overwrite_obs` | basename, `True` | Observation name in a hit database, and whether to replace one already there. |

To search many files, use `hyperseti.survey.find_et_batch` (one worker per GPU, whole files each, with the
hits gathered in one hit database) or `findET` with several inputs; see [command-line tools](cli.md).

## Screening

The optional `screening` section applies telescope-specific interference rules to the final hit table and adds
`screen_pass` and `screen_flags` columns:

```python
config['screening'] = {'rules': 'gbt_seticore2',   # bundled rule set, YAML path, dict, or a list of these
                       'drop': False}              # True: remove failing hits
```

[Hit screening](screening.md) explains the rules, the bundled rule sets (including multi-beam checks) and how
to write your own.

## Output formats

`find_et(..., filename_out=...)` writes the hits as CSV (`.csv`), a turboSETI `.dat` file, a seticore-compatible
`.hits` file, per-hit cutouts (`.stamps.h5`), or otherwise a hit database (`.hitdb` or `.h5`), chosen by the
extension or `filetype_out`. Hit databases are opened in append mode: each search adds one observation (named
by `obs_id`, default the input file's basename) and keeps the others. The optional `output` section sets
options for these files:

```python
config['output'] = {
    'barycentric': True,                            # .dat Corrected_Frequency: barycentric (default True)
    'telescope': None,                              # override the telescope used for the correction
    'stamps': {'padding': 40, 'normalized': False}, # .stamps.h5 cutouts
}
```

See [output formats](outputs.md) for what each format holds, and [`hsconvert`](cli.md#hsconvert) to convert
files you have already written.

## Cadence (ON-OFF) search

To search a cadence of ON and OFF scans for events, use `hyperseti.survey.run_cadence` (scans searched in
parallel across GPUs) or `find_et_cadence`, or `findET --cadence`; see [cadence search](cadence.md).

## YAML config

A config can also be loaded from a YAML file (pass its path to `find_et`, or load it with
`hyperseti.load_config()`). It holds the same sections, and only needs the options it changes:

```yaml
# example.yaml
preprocess:
  blk_sk: true
dedoppler:
  kernel: ddsk
  max_dd: 4.0
hitsearch:
  threshold: 20
pipeline:
  n_boxcar: 4
  blank_hits:
    n_blank: 4
    padding: 16
screening:
  rules: gbt_seticore2
```
