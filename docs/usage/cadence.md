# Cadence (ON-OFF) search

A single observation cannot tell a distant transmitter from local interference, because both can produce a
drifting narrowband hit. A 'cadence' separates them by alternating between the target (ON) and other
positions on the sky (OFF). For example, the six-scan `ABACAD` cadence observes target `A` three times,
with a different OFF position between each. A signal from the target appears only in the ON scans, while
local interference usually appears in the OFF scans too.

Hyperseti calls a signal that passes this test an 'event': it is seen in every ON scan, along a consistent
drift path, and in no OFF scan. For the mathematical and algorithmic details of both event-search methods,
see [Cadence filtering](../pipeline/cadence_filtering.md).

## Running a cadence search

`find_et_cadence` runs `find_et` on every scan, then searches the hit tables for events:

```python
import hyperseti

cadence = hyperseti.find_et_cadence(
    filenames,
    pipeline_config='cadence',       # built-in cadence preset (uses plan='optimal')
    pattern='ABACAD',
    off_threshold=10,                # lower threshold for OFFs
    method='seticore',               # event search method
    method_kwargs={'drift_tol': 0.05},  # allow for drift uncertainty / acceleration
    gulp_size=2**18,
)
events, scans = cadence              # tuple unpacking works, or use cadence.events / cadence.summary()
```

The arguments are:

* `filenames`: the scans, in time order.
* `pipeline_config`: the [pipeline config](config.md), preset name (`'cadence'`, `'gbt'`, ...), YAML path, or `None` (defaults to `'cadence'`).
* `pattern`: the cadence, as a string with one letter per scan, in which the first letter marks the ON scans, or as a list of booleans (`True` for ON).
* `off_threshold`: the hitsearch threshold for OFF scans. A lower threshold than the ON scans' makes the OFF veto stricter, because weaker interference in an OFF scan then counts against an event; seticore2 uses 5. By default, OFF scans use the same threshold as ON scans.
* `method` and `method_kwargs`: the event search method and its settings, described below.
* `db_out`: optional `.hitdb` path to save every scan's hit table into a `HitDatabase`.
* Any other keyword arguments, such as `gulp_size`, `gpu_id`, and `verbose`, go to `find_et`.

`find_et_cadence` returns a `CadenceResult` object that unpacks cleanly as `events, scans = find_et_cadence(...)` and also provides helper methods: `.summary()`, `.find_events(...)`, `.label_hits(...)`, `.view_event(...)`, `.plot_hits()`, `.browse_scan(idx)`, and `.to_db(...)`. The `events` table has an
`event_id`, the `scan_idx` and `filename` of the scan, and every column of the matched hit.

All scans must have the same channel width and sampling time, or `find_et_cadence` raises an error. It logs a
warning if the scans have different numbers of time steps, if the ON scans have different source names, or
if an OFF scan has the ON source name.

Use the `optimal` [dedoppler plan](../pipeline/dedoppler.md#drift-rate-plans) for cadence searches, and set a non-zero `drift_tol` (e.g. `0.05` Hz/s) for real spacecraft or accelerating targets. For example, across the 21-minute 6-scan Green Bank Telescope cadence of Voyager 1, Earth's rotation causes Voyager's drift rate to accelerate from `-0.3674 Hz/s` in scan 0 to `-0.4286 Hz/s` in scan 4 ($\ddot{f} \approx -4.8\times 10^{-5}\text{ Hz/s}^2$). This shifts the arrival frequency in scan 4 by ~10 channels relative to linear extrapolation from scan 0 (right at `wiggle_on=10`), so setting `drift_tol=0.05` gives safe headroom across longer cadences or faster-accelerating targets (see [Tutorial 2](../tutorials/02_voyager_cadence.ipynb)).

If you [screen](screening.md) hits with `drop: False`, the hits that fail screening still take part in the
event search, including in the OFF-scan veto.

## The seticore method

The bundled `'seticore'` method follows the event search in seticore and seticore2 (`find_events.cpp`).
The first scan must be an ON scan. For each hit in the first scan, the method:

1. Extrapolates the hit's drift path to the start time of every other ON scan (per `beam_idx` when multi-beam hits are present), and requires exactly one hit in that scan to start within `wiggle_on` channels of the predicted channel (and optionally within `max_drift_diff` Hz/s).
2. Takes the range of channels covered by the drift paths of those matched ON hits.
3. Counts the hits in every scan whose drift-path interval `[min(i0, i1), max(i0, i1)]` overlaps that range widened by `wiggle_off` channels on either side (per `beam_idx` when present). Each ON scan must have exactly one, and each OFF scan none.

As in seticore, hits with zero drift rate are removed from the ON scans first. The settings, passed as `method_kwargs`, are:

| Setting | Default | Description |
|---|---|---|
| `wiggle_on` | `10` | Channel tolerance for matching hits in ON scans (seticore: 10). |
| `wiggle_off` | `50` | Channels added either side of the range for the ON/OFF count (seticore: 50). |
| `snr_on` | `None` | Minimum S/N for ON hits (`None`: use all hits). |
| `snr_off` | `None` | Minimum S/N for an OFF hit to veto an event (`None`: all hits). |
| `remove_zero_drift` | `True` | Drop zero-drift hits from ON scans (seticore: `True`). |
| `drift_tol` | `0.0` | Drift-rate uncertainty in Hz/s, which widens the ON matching window over time. |
| `max_drift_diff` | `None` | Optional maximum `\|drift_rate − drift_first\|` (Hz/s) across matched ON hits. |

The `drift_tol` setting allows for error in the measured drift rate, and for drift rates that change over the
cadence, as a spacecraft's does. The ON matching window grows by `|t_scan − t_first| × drift_tol / Δf` channels,
where `t_scan − t_first` is the time since the first scan started and `Δf` is the channel width. For example,
with `drift_tol = 0.01` Hz/s and 2.79 Hz channels, an ON scan starting 1500 s after the first gets a window
6 channels wider. The default of 0 reproduces seticore's fixed window.

This method differs from seticore2 in five ways:

* Hits are matched on a common frequency grid, so the scans need not share the same first-channel frequency.
* The predicted channel uses the drift rate itself, rather than a rounded number of drift steps.
* The range check in step 3 is from `low − wiggle_off` to `high + wiggle_off` and checks full drift-interval overlap; seticore2 uses `high − wiggle_off` for the upper limit, which appears to be a typo.
* Multi-beam hit tables isolate ON matches and OFF vetoes per `beam_idx`.
* A range with two or more hits counts as two or more, whereas seticore2 can miss a second hit beyond the range.

## The HDBSCAN method

The `'hdbscan'` method (`HDBSCANEventSearch`) uses a fast $O(N \log N)$ pre-filter followed by density-based clustering (`sklearn.cluster.HDBSCAN`) and signal-property matching to separate ON-only events from RFI:

0. **Pre-HDBSCAN candidate pruning** (when `prefilter=True`, default): Drops zero-drift ON hits, single-scan/incomplete ON hits that cannot reach `min_on_scans`, and obvious persistent ON+OFF matches within `pre_off_distance`, sending only surviving ON candidates and nearby OFF hits (`prefilter_pass=True`) into HDBSCAN.
1. **Track clustering across scans**: Hits are compared pairwise at the **time midpoint** between two observations, $t_m = (t_1 + t_2)/2$:

   $$\Delta f_{\text{mid}} = (f_2 - f_1) - \frac{1}{2}(\dot{f}_1 + \dot{f}_2)(t_2 - t_1)$$

   Because linear extrapolation from both endpoints meets at the midpoint, $\Delta f_{\text{mid}} = 0$ for both constant-drift signals and signals with constant frequency acceleration ($\ddot{f} \neq 0$). Pairwise distances normalize $\Delta f_{\text{mid}}$ by $\sqrt{\sigma_f^2 + (\sigma_{\dot{f}} |\Delta t|)^2}$, drift differences by $\sqrt{\sigma_{\dot{f}}^2 + (\sigma_{\ddot{f}} |\Delta t|)^2}$, and spectral kurtosis (`ddsk` or `hit_sk`, transformed via $\log(1 + \max(\text{SK}, 0))$) plus any `extra_features`. An OFF hit crossing an ON track at a different drift rate, or with very different SK, does not false-veto the ON track.
2. **Frequency comb detection**: Track summaries are checked for narrowband combs spaced at fixed frequency offsets (e.g. a drifting 100 Hz RFI comb), tolerating missing teeth up to `comb_max_gap`. Combs containing any OFF-scan hit veto all member tracks (including ON-only teeth), whereas ON-only multi-tone signals (such as Voyager carrier + sidebands) are preserved unless `max_on_only_comb_size` is set.
3. **Non-local property clustering**: Tracks are clustered with HDBSCAN in normalized `(drift_rate, SK, ...)` space regardless of frequency. Any ON track falling in a property cluster with at least `property_min_off_tracks` OFF-contaminated tracks is vetoed as `property_rfi`.

```python
events, scans = find_et_cadence(filenames, 'cadence', pattern='ABACAD',
                                method='hdbscan',
                                method_kwargs={'drift_tol': 0.05, 'accel_tol': 1e-4, 'ddsk_tol': None})
```

For full per-hit diagnostics (`prefilter_pass`, `cluster_id`, `track_id`, `comb_id`, `comb_spacing_hz`, `comb_size`, `property_cluster_id`, `is_rfi`, `rfi_reason`, `is_event`, `event_id`), call `HDBSCANEventSearch(...).label_hits(scans)` directly (summary counts are also stored in `last_prefilter_stats_`).

Key `method_kwargs` settings (defaults are derived from channel width and scan duration when `None`):

| Setting | Default | Description |
|---|---|---|
| `freq_tol_hz` | `10 * \|foff\|` | Midpoint frequency matching scale (Hz) at $\Delta t = 0$. |
| `drift_tol` | `max(2*\|foff\|/dur, 1e-3)` | Drift-rate tolerance (Hz/s), also widens midpoint window with $\|\Delta t\|$. |
| `accel_tol` | `0.0` | Drift-rate acceleration allowance (Hz/s²) for changing drift rates. |
| `ddsk_tol` | `0.75` | Scale on $\log(1 + \text{SK})$ (`ddsk` or `hit_sk`; `None` disables SK matching). |
| `extra_features` | `None` | Dict `{col: scale}` or `{col: (scale, transform_fn)}` for extra hit columns. |
| `detect_combs` | `True` | Detect drifting or static frequency combs across tracks. |
| `comb_min_spacing_hz` / `comb_max_spacing_hz` | `20.0` / `1e5` | Fundamental comb spacing range (Hz). |
| `max_on_only_comb_size` | `None` | Optional size threshold above which even ON-only combs are vetoed. |
| `enable_property_clustering` | `True` | Cluster tracks non-locally by `(drift_rate, SK, ...)`. |
| `property_min_off_tracks` | `2` | Minimum OFF-contaminated tracks to veto a property cluster. |
| `prefilter` | `True` | Prune zero-drift, incomplete ONs, and obvious OFF matches before HDBSCAN. |
| `pre_off_distance` | `None` | Normalized direct OFF-match pre-veto radius (auto-derived when `None`). |

## Searching and plotting saved hit tables

To run the event search again without a GPU, for example with other settings, call `find_events` on the `scans` list that
`find_et_cadence` returned. This skips the GPU hit search:

```python
from hyperseti.cadence import find_events
from hyperseti.plotting import plot_event

events = find_events(scans, method='seticore', wiggle_on=20)
plot_event(events, scans, event_id=0, padding=128)
```

To build `scans` from hit tables you saved earlier, create one `Scan` per file with
`Scan.from_data_array(hit_table, data_array, is_on)`, where `data_array` is the scan's data loaded with
`hyperseti.io.load_data`.

## Adding an event search method

Event search methods are pluggable. To add one, subclass `EventSearch`, give it a `name`, implement
`find_events(scans)` so that it returns a DataFrame in the format described above, and register it:

```python
from hyperseti.cadence import EventSearch, register_event_search

@register_event_search
class MyEventSearch(EventSearch):
    name = 'mine'

    def __init__(self, my_param=1.0):
        self.my_param = my_param

    def find_events(self, scans):
        ...   # return a DataFrame with event_id, scan_idx, filename and hit columns
        return events
```

You can then select it with `find_et_cadence(..., method='mine', method_kwargs={'my_param': 2.0})`.
