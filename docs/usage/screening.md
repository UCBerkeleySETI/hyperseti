# Hit screening

Most hits in a real observation are radio-frequency interference (RFI), and each telescope has its own
interference environment. Screening applies a set of telescope-specific rules to the final hit table and
marks each hit as passing or failing. The rules test the interference features that the pipeline measures
for every hit, such as the [spectral kurtosis along its drift path](../pipeline/hitsearch.md#hit-table-columns),
and can treat known interference bands differently from the rest of the spectrum.

## Enabling screening

To screen hits in `find_et`, add a `screening` section to the pipeline config:

```python
config['screening'] = {'rules': 'gbt_seticore2',   # bundled rule set, YAML file path, dict, or a list of these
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
| `multibeam` | 64 | The same frequency and drift rate is detected in at least `min_beams` beams (see [multi-beam checks](#multi-beam-checks)). |
| `beam_contrast` | 128 | The hit's S/N is less than `min_snr_contrast` times its S/N in another beam. |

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

## Multi-beam checks

Receivers with several beams, such as the Parkes multibeam receiver or MeerKAT's tied-array beams, observe
several positions on the sky at once. A signal from a point on the sky is strongest in the beam that points
at it, and appears in at most a few neighbouring beams that overlap it. Interference instead enters through
the sidelobes, so it appears in many beams at the same frequency and drift rate. The multi-beam checks use
this difference. Unlike the other checks, they compare each hit with the other hits in the table, so the
hit table must hold the hits from every beam of the observation, as `find_et` returns for multi-beam files.

Add a `multibeam` section to a rule set:

```yaml
multibeam:
  min_beams: 3              # flag if seen in >= 3 beams (counting the hit's own)
  freq_tol_hz: 10.0         # hits coincide if f_start differs by <= 10 Hz
  drift_tol: 0.05           #   and drift_rate by <= 0.05 Hz/s
  min_snr_contrast: null    # e.g. 1.5: flag hits not 1.5 times stronger than in every other beam
  group_by: null            # column(s) that separate observations, e.g. obs_id
```

Two hits coincide when their `f_start` values differ by at most `freq_tol_hz` and their drift rates by at
most `drift_tol`. Hyperseti compares each pair of hits directly, so coincidence is not transitive. For each
hit, screening counts the distinct beams with a coinciding hit, including the hit's own beam. Repeated hits
in one beam, such as those from overlapping gulps, count once. A hit fails the `multibeam` check when this
count reaches `min_beams`. Set `min_beams` above the number of beams that one source can appear in: 2 or 3
for beams that overlap at their half-power points.

The `beam_contrast` check is off by default. It compares the hit's S/N with the highest S/N among
coinciding hits in other beams. A hit with no coinciding hit in another beam always passes. A source
between two beams gives two hits of similar S/N, so this check would reject both. Use it only where beams
do not overlap, or with a low `min_snr_contrast`. If the hit table has per-beam S/N columns
`b{k}_path_snr` (the S/N along the hit's drift path in beam k), the contrast uses those instead:
`b{beam}_path_snr` divided by the largest of the other beams' values.

With a `multibeam` section, screening adds two columns: `mb_n_beams` (the beam count) and
`mb_snr_contrast` (the contrast, which is infinite with no other beam). The section applies to the whole
table, not per region. If the rule set names a `telescope`, the checks apply only to that telescope's hits,
as for the other checks. You can also call `multibeam_coincidence(hits, freq_tol_hz, drift_tol)` from
`hyperseti.screening` directly. For a single-beam table, every hit is in one beam and passes.

Hyperseti includes a generic `multibeam` rule set (`min_beams: 3`, `freq_tol_hz: 10`, `drift_tol: 0.05`)
with no telescope and no other checks. To combine it with a telescope's rules, give a list of rule sets.
Hyperseti applies each rule set and combines the flags:

```python
config['screening'] = {'rules': ['gbt_seticore2', 'multibeam']}
```

## The GBT rule set

The `gbt_seticore2` rule set reproduces the hit screener in seticore2 for the Green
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
multibeam:                  # optional: multi-beam checks (see above)
  min_beams: 3
  freq_tol_hz: 10.0
  drift_tol: 0.05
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
