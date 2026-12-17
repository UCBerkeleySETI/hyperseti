# Hit screening

Most hits in a real observation are radio-frequency interference (RFI), and each telescope has its own
interference environment. Screening applies a set of telescope-specific rules to the final hit table and
marks each hit as passing or failing. The rules test the interference features that the pipeline measures
for every hit, such as the [spectral kurtosis along its drift path](../pipeline/hitsearch.md#hit-table-columns),
and can treat known interference bands differently from the rest of the spectrum.

## Enabling screening

To screen hits in `find_et`, add a `screening` section to the pipeline config:

```python
config['screening'] = {'rules': 'gbt_seticore2',   # bundled rule set, YAML file path, or dict
                       'drop': False}              # True: remove hits that fail
```

Screening adds two columns to the hit table:

* `screen_pass`: `True` if the hit passed every rule.
* `screen_flags`: a bitmask of the checks the hit failed, which is 0 for a passing hit.

With `drop: True`, failing hits are removed from the table instead. The rules are matched against the
`telescope_id` in the input file header; to override it, add `'telescope': 'GBT'` (a name or a sigproc
telescope ID) to the `screening` section.

Some checks use hit columns that only certain preprocessing options produce. The block SK check needs
`config['preprocess']['blk_sk']`, and is skipped without it; the broadband part of the zero-drift check
needs it too. The flagged-fraction check needs `sk_flag`, because `flag_frac` is 0 without it. The `hit_sk`
column is always present.

## How the rules are applied

A rule set has default parameters, which apply to every hit, and a list of frequency regions, which override
the defaults for hits inside them. Hyperseti matches regions on the lowest frequency along the hit's drift
path, with inclusive limits, and applies every matching region in the order listed. A later region therefore
overrides an earlier one, so list specific sub-ranges after the wider range they sit in.

A hit fails a check, and gets the matching bit in `screen_flags`, when:

| Check | Bit | Fails when |
|---|---|---|
| `region_reject` | 1 | The hit lies in a region with `reject: true`. |
| `blk_sk` | 2 | `blk_sk >= blk_sk_limit` (or `NaN` when `reject_nan=True`). |
| `zero_drift_bb` | 4 | The hit lies in a broadband segment or in any listed region, and falls in `(zero_drift_low, zero_drift_high)` (inclusive of `0.0` if only one bound is set). |
| `hit_sk` | 8 | `hit_sk >= hit_sk_limit` (or `NaN` when `reject_nan=True`). |
| `zero_drift` | 16 | `drop_zero_drift` is set and `abs(drift_rate) < zero_drift_tol` (default 1e-6 Hz/s). |
| `flag_frac` | 32 | `flag_frac > max_flag_frac` (or `NaN` when `reject_nan=True`). |

A limit left out of the rule set, or set to `null`, switches its check off. To decode a `screen_flags` value,
use `describe_flags`:

```python
from hyperseti.screening import describe_flags
describe_flags(10)      # ['blk_sk', 'hit_sk']
```

A rule set that names a top-level `telescope` applies only to observations from that telescope. If the observation is
from another telescope, or its telescope is unknown, every hit passes and hyperseti logs a warning, so a
GBT rule set is never applied to Parkes data by mistake. Regions may also restrict by `telescope`; omit top-level
`telescope` (or pass a list such as `[GBT, ATA]`) if a single rule file defines regions for multiple telescopes.

## The GBT rule set

Hyperseti includes one rule set, `gbt_seticore2`, which reproduces the hit screener in seticore2 for the Green
Bank Telescope. Its defaults reject hits with `blk_sk >= 2.0` or `hit_sk >= 15.0`, and hits drifting at
less than 0.1 Hz/s in either direction where they lie in a broadband segment or a listed region. Its 28 regions tighten
or loosen these limits in known interference bands; for example, the 1525–1585 MHz band around the L1 signals of the
global navigation satellite systems (GNSS) uses `hit_sk_limit: 3.0` and widens the zero-drift veto to ±0.5 Hz/s. Four of the regions reject
every hit. The rule file is `hyperseti/rules/gbt_seticore2.yaml`, and the comment on each region names the
Breakthrough Listen compute node it came from.

To reproduce seticore2's screening, enable block SK as well, because its rules test both block SK and hit SK:

```python
config['preprocess']['blk_sk'] = True
config['screening'] = {'rules': 'gbt_seticore2'}
```

## Writing a rule set

A rule set is a YAML file, or the equivalent Python dict, with a name, an optional telescope, the default
parameters and a list of regions:

```yaml
name: my_rules
telescope: GBT              # rule set only applies to this telescope (name or sigproc ID)
defaults:                   # parameters applied to every hit
  blk_sk_limit: 2.0         #   reject if blk_sk >= limit
  hit_sk_limit: 15.0        #   reject if hit_sk >= limit
  zero_drift_low: -0.1      #   zero-drift veto range (Hz/s), applied in broadband
  zero_drift_high: 0.1      #   segments and inside any matching region
  drop_zero_drift: false    #   reject |drift_rate| < zero_drift_tol everywhere
  zero_drift_tol: 1.0e-6
  max_flag_frac: null       #   reject if flag_frac > value
regions:                    # frequency ranges (MHz, inclusive, on lowest hit frequency)
  - {name: band_a, f_lo: 790, f_hi: 880, hit_sk_limit: 3.0}
  - {name: bad, f_lo: 2245, f_hi: 2255, reject: true}
  - {name: x, f_lo: 1, f_hi: 2, telescope: GBT}   # regions may also restrict by telescope
```

Give the file path as `rules`, or put the file in `hyperseti/rules/` to use it by name. The telescope can be
a sigproc telescope ID or one of these names: `fake`, `arecibo`, `ooty`, `nancay`, `parkes`, `jodrell`,
`gbt` (or `greenbank`), `gmrt`, `effelsberg`, `ata`, `srt`, `lofar`, `vla` and `meerkat`. Names ignore case,
spaces, hyphens and underscores.

## Screening a saved hit table

To screen a hit table outside `find_et` (this works on CPU without CuPy), for example to try other rules on saved results, call
`screen_hits` directly:

```python
from hyperseti.screening import screen_hits
screened = screen_hits(hit_table, 'gbt_seticore2', telescope='GBT', drop=False, reject_nan=True)
```

If you leave out `telescope`, `screen_hits` uses the hit table's `telescope_id` column, if it has one. By default (`reject_nan=True`), `NaN` values in `blk_sk`, `hit_sk`, or `flag_frac` fail the corresponding rule when a limit is configured; pass `reject_nan=False` to let `NaN` entries pass.
