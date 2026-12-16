## Pipeline config

The main search function, `find_et`, accepts a Python dict as its primary configuration.

The pipeline config dict has for primary keys, each of which holds its own config dict:

* `preprocess`: For pre-processing tasks (normalizing and blanking data).
* `deoppler`: For options controlling dedoppler search.
* `hitsearch`: Searching for hits in dedoppler space.
* `pipeline`: Control and iteration of dedoppler/hitsearch.
* `screening` (optional): Telescope-specific RFI rules applied to the final hit table.


Dicts within the pipeline config dict are passed as kwargs to functions that are called in the pipeline. For example, the `config['dedoppler']` dict is passed with the following invocation:

```python
self.dedopp, self.dedopp_sk = dedoppler(self.data_array, **self.config['dedoppler'])
```

Which passes to the `dedoppler.dedoppler()` method:

```python
def dedoppler(data_array: DataArray, 
              max_dd: u.Quantity, 
              min_dd: u.Quantity=None, 
              boxcar_size: int=1, 
              kernel: str='dedoppler', 
              apply_smearing_corr: bool=False, 
              plan: str='stepped') -> DataArray:
```

A full configuration looks like:

```python
config = {
    'preprocess': {
        'sk_flag': True,                        # Apply spectral kurtosis flagging
        'normalize': True,                      # Normalize data
        'blank_edges': {'n_chan': 32},          # Blank edges channels
        'blank_extrema': {'threshold': 100000}  # Blank ridiculously bright signals before search
    },
    'dedoppler': {
        'kernel': 'ddsk',                       # Doppler + kurtosis doppler (ddsk)
        'max_dd': 5.0,                          # Maximum dedoppler delay, 5 Hz/s
        'min_dd': None,                         # Minimum delay (None means symmetric with max, -5 to 5 Hz/s)
        'apply_smearing_corr': False,           # Correct  for smearing within dedoppler kernel 
                                                # NOTE: set to False if using multiple boxcars
        'plan': 'stepped'                       # Dedoppler trial spacing plan (stepped = less memory)
    },
    'hitsearch': {
        'threshold': 20,                        # SNR threshold above which to consider a hit
        'min_fdistance': None                   # Automatic calculation of min. channel spacing between hits
    },
    'pipeline': {
        'n_boxcar': 10,                         # Number of boxcar trials to apply (10 stages, 2^10 channels)
                                                # Boxcar is a moving average to compensate for smearing / broadband. 
                                                # NOTE: Use EITHER boxcars OR smearing correction, not both.
        'merge_boxcar_trials': True,            # Merge hits at same frequency that are found in multiple boxcars
        'blank_hits': 
          {'n_blank': 4,                        # Do 4 rounds of iterative blanking
           'padding': 16 }                      #  
    }
}
```

### Preprocessing options

| Key | Default | Description |
|---|---|---|
| `dc_spike` | `False` | Replace the DC bin at the centre of each coarse channel. `True`, or `{'n_chan': 1, 'n_avg': 4}` (bins to replace; bins either side to average). Needs fine channels per coarse channel, from the `nfpc` header keyword or a known Breakthrough Listen channelisation. |
| `sk_flag` | `False` | Spectral kurtosis channel flagging before normalisation. Options go in a top-level `sk_flag` dict. Note: by default both tails are flagged, so steady narrowband tones (low SK) are flagged too. |
| `normalize` | `False` | Convert data to units of S/N. |
| `bandpass` | `None` | `None`/`'poly'`: subtract a polynomial of degree `poly_fit` (works well when a gulp is much smaller than a coarse channel). `'moving_average'`: divide by a robust (outlier-clipped) moving average of the time-averaged spectrum, giving uniform noise even where the gain varies. |
| `poly_fit` | `0` | Polynomial degree for `'poly'` bandpass (0 = none). |
| `bandpass_n_points` | `10000` | Data points per moving-average window: window = `bandpass_n_points / N_time` channels, so the bandpass error is ~1% of the noise. |
| `bandpass_window` | `None` | Moving-average window in channels (overrides `bandpass_n_points`). |
| `noise` | `'std'` | `'std'` (mean / standard deviation) or `'mad'` (median / 1.4826 x median absolute deviation, robust to RFI). |
| `blk_sk` | `False` | Block spectral kurtosis and broadband RFI detection per subband (seticore2 method). `True`, or `{'n_chan_subband': 8192, 'n_dilate': 3, 'z_det': 5.0}`. Adds `blk_sk` and `in_bb_segment` hit columns. |
| `blank_edges` | - | `{'n_chan': N}`: zero N channels at each gulp edge. |
| `blank_extrema` | - | `{'threshold': X}`: zero normalised values above X. |

Choose `gulp_size` to be much smaller than a coarse channel (and a divisor of it), so
bandpass removal works well; `find_et` warns if gulps straddle coarse channel edges.

### Hit columns

Besides drift rate, frequency and S/N, each hit records `t_start`/`t_end` (MJD),
`duration` (s), `f_end` (MHz), `coarse_channel` and `coarse_channel_idx`, and per-hit
RFI features: `power` (mean excess power per time sample, input units), `hit_sk`
(spectral kurtosis of the raw data along the drift path: ~1 for noise, ~0 for a
steady tone), `flag_frac` (fraction of the path on SK-flagged channels), and `blk_sk`
/ `in_bb_segment` if `blk_sk` is enabled.

### Screening

```python
config['screening'] = {'rules': 'gbt_seticore2',   # bundled rule set, YAML path, or dict
                       'drop': False}              # True: remove failing hits
```

Rules are checked against the file's `telescope_id`, so a GBT rule set is not applied
to Parkes data. `gbt_seticore2` reproduces seticore2's hit screener (block SK, hit SK
and zero-drift limits, with frequency-range overrides). Hits get `screen_pass` and
`screen_flags` columns; see `hyperseti/screening.py` for the rule file format.

### Output formats

`find_et(..., filename_out=...)` writes CSV (`.csv`), a hit database (`.hitdb`/`.h5`),
a turboSETI `.dat` file (`.dat`) or a seticore-compatible Cap'n Proto file (`.hits`,
needs `pycapnp`). Existing CSV / hit-database outputs can be converted with
`hsconvert hits.csv --input obs.h5 --to dat` (or `--to hits`).

### Cadence (ON-OFF) search

```python
from hyperseti.cadence import find_et_cadence
events, scans = find_et_cadence(filenames, config, pattern='ABACAD',
                                off_threshold=10,                  # lower threshold for OFFs
                                method='seticore',                 # event search method
                                method_kwargs={'drift_tol': 0.0},  # 0 = seticore's fixed window
                                gulp_size=2**18)
```

The `seticore` method follows seticore/seticore2: a hit in every ON scan along the
extrapolated drift path (within `wiggle_on` channels, widened by `drift_tol`), and no
hit near it in any OFF scan. Use the `optimal` dedoppler plan for cadence searches:
the `stepped` plan's coarser drift resolution makes extrapolation across scans less
accurate. New methods can be added by subclassing `hyperseti.cadence.EventSearch`
and registering with `@register_event_search`.

### YAML config

Pipeline configuration can also be loaded from a YAML file using the `io.load_config()` method.

```yaml
# example.yaml
preprocess:
  blank_edges:
    n_chan: 32
  normalize: true
  sk_flag: true
dedoppler:
  apply_smearing_corr: true
  kernel: ddsk
  max_dd: 10.0
  min_dd: null
  plan: stepped
hitsearch:
  min_fdistance: null
  threshold: 20
pipeline:
  merge_boxcar_trials: true
  n_boxcar: 1
  blank_hits: 
    n_blank: 4, 
    padding: 16
```