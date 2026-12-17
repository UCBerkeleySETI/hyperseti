# Cadence (ON-OFF) search

A single observation cannot tell a distant transmitter from local interference, because both can produce a
drifting narrowband hit. A 'cadence' separates them by alternating between the target (ON) and other
positions on the sky (OFF). For example, the six-scan `ABACAD` cadence observes target `A` three times,
with a different OFF position between each. A signal from the target appears only in the ON scans, while
local interference usually appears in the OFF scans too.

Hyperseti calls a signal that passes this test an 'event': it is seen in every ON scan, along a consistent
drift path, and in no OFF scan.

## Running a cadence search

`find_et_cadence` runs `find_et` on every scan, then searches the hit tables for events:

```python
from hyperseti.cadence import find_et_cadence

config['dedoppler']['plan'] = 'optimal'                        # see note below
events, scans = find_et_cadence(filenames, config, pattern='ABACAD',
                                off_threshold=10,                  # lower threshold for OFFs
                                method='seticore',                 # event search method
                                method_kwargs={'drift_tol': 0.0},  # 0 = seticore's fixed window
                                gulp_size=2**18)
```

The arguments are:

* `filenames`: the scans, in time order.
* `config`: the [pipeline config](config.md), used for every scan.
* `pattern`: the cadence, as a string with one letter per scan, in which the first letter marks the ON scans, or as a list of booleans (`True` for ON).
* `off_threshold`: the hitsearch threshold for OFF scans. A lower threshold than the ON scans' makes the OFF veto stricter, because weaker interference in an OFF scan then counts against an event; seticore2 uses 5. By default, OFF scans use the same threshold as ON scans.
* `method` and `method_kwargs`: the event search method and its settings, described below.
* Any other keyword arguments, such as `gulp_size` and `gpu_id`, go to `find_et`.

`find_et_cadence` returns two things: `events`, a DataFrame with one row for each ON-scan hit of each event,
and `scans`, a list of `Scan` objects holding each scan's hit table and metadata. The `events` table has an
`event_id`, the `scan_idx` and `filename` of the scan, and every column of the matched hit.

All scans must have the same channel width and sampling time, or `find_et_cadence` raises an error. It logs a
warning if the scans have different numbers of time steps, if the ON scans have different source names, or
if an OFF scan has the ON source name.

Use the `optimal` [dedoppler plan](../pipeline/dedoppler.md#drift-rate-plans) for cadence searches. The
event search extrapolates each hit's drift rate across several scans, and the `stepped` plan's coarser
drift-rate steps at high drift rates make that extrapolation less accurate. For example, on a six-scan
Green Bank Telescope cadence of Voyager 1, with the example config from the README and `gulp_size=2**18`, the example above
finds the Voyager carrier as an event with the `optimal` plan, but finds no events with the `stepped` plan.

If you [screen](screening.md) hits with `drop: False`, the hits that fail screening still take part in the
event search, including in the OFF-scan veto.

## The seticore method

The bundled `'seticore'` method follows the event search in seticore and seticore2 (`find_events.cpp`).
The first scan must be an ON scan. For each hit in the first scan, the method:

1. Extrapolates the hit's drift path to the start time of every other ON scan, and requires exactly one hit in that scan to start within `wiggle_on` channels of the predicted channel.
2. Takes the range of channels covered by the drift paths of those matched ON hits.
3. Counts the hits that start within that range, widened by `wiggle_off` channels either side, in every scan. Each ON scan must have exactly one, and each OFF scan none.

As in seticore, hits with zero drift rate are removed from the ON scans first. The settings, passed as `method_kwargs`, are:

| Setting | Default | Description |
|---|---|---|
| `wiggle_on` | `10` | Channel tolerance for matching hits in ON scans (seticore: 10). |
| `wiggle_off` | `50` | Channels added either side of the range for the ON/OFF count (seticore: 50). |
| `snr_on` | `None` | Minimum S/N for ON hits (`None`: use all hits). |
| `snr_off` | `None` | Minimum S/N for an OFF hit to veto an event (`None`: all hits). |
| `remove_zero_drift` | `True` | Drop zero-drift hits from ON scans (seticore: `True`). |
| `drift_tol` | `0.0` | Drift-rate uncertainty in Hz/s, which widens the ON matching window over time. |

The `drift_tol` setting allows for error in the measured drift rate, and for drift rates that change over the
cadence, as a spacecraft's does. The ON matching window grows by `|t_scan − t_first| × drift_tol / Δf` channels,
where `t_scan − t_first` is the time since the first scan started and `Δf` is the channel width. For example,
with `drift_tol = 0.01` Hz/s and 2.79 Hz channels, an ON scan starting 1500 s after the first gets a window
6 channels wider. The default of 0 reproduces seticore's fixed window.

This method differs from seticore2 in four ways:

* Hits are matched on a common frequency grid, so the scans need not share the same first-channel frequency.
* The predicted channel uses the drift rate itself, rather than a rounded number of drift steps.
* The range check in step 3 is from `low − wiggle_off` to `high + wiggle_off`; seticore2 uses `high − wiggle_off` for the upper limit, which appears to be a typo.
* A range with two or more hits counts as two or more, whereas seticore2 can miss a second hit beyond the range.

## Searching saved hit tables

To run the event search again, for example with other settings, call `find_events` on the `scans` list that
`find_et_cadence` returned. This skips the hit search:

```python
from hyperseti.cadence import find_events
events = find_events(scans, method='seticore', wiggle_on=20)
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
