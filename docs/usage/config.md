# Pipeline configuration

A pipeline config is a nested dictionary (or YAML file) with six sections: `preprocess`, `dedoppler`,
`hitsearch`, `pipeline`, `screening`, and `output`. The exhaustive machine-readable schema (every key, type,
allowed value, numeric bound, and default) lives in `hyperseti/config_schema.yml`, and `merge_config()` /
`resolve_config()` validate configs against it via `hyperseti.config.validate_config()`.

Values that are derived from the data or the file header are written `auto` (`gulp_size`, `n_overlap`,
`min_dd`, `min_fdistance`, `bandpass.window_size`, `nfpc`, `dc_bin`, `telescope`). `null` is accepted as an
input alias for `auto` in those keys, so older configs keep working; elsewhere `null` means "none" (for
example `blank_extrema.threshold`).

You only need to specify the keys you want to change. Shorthand values (e.g. `sk_flag: false`,
`blank_edges: 32`, `block_sk: true`, `bandpass: poly`, `iterative_blanking: false`) and legacy flat keys
(with a `DeprecationWarning`) are automatically expanded into the canonical nested form.

## Presets

`hyperseti.config.default_config(preset, **overrides)` builds a complete, validated config from a named
preset:

| Preset | Differences from `standard` | Use for |
|---|---|---|
| `'standard'` | *(is `DEFAULT_CONFIG`)* | General single-file narrowband searches |
| `'cadence'` | `preprocess.block_sk.enabled: true`, `dedoppler.plan: 'optimal'` | Multi-scan ON/OFF cadences |
| `'gbt'` | As `'cadence'`, plus `screening: {enabled: true, rules: 'gbt_seticore2', drop: false}` | GBT cadences with seticore-style RFI screening |
| `'wideband'` | `pipeline.n_boxcar: 10` | Signals wider than a channel (widths 1–512 ch) |

## Defaults (full canonical schema)

The defaults aim to give a calibrated, low-false-positive narrowband search on Breakthrough Listen-style
filterbank data without tuning. On the Voyager 1 test file, turning bandpass flattening off gives ~450 false
hits at the coarse-channel edges, and turning the smearing correction off drops the carrier S/N from ~1095
to ~788 and misses one of the five Voyager signals.

```yaml
preprocess:
  dc_spike:
    enabled: auto          # 'auto' | true | false (auto: on when nfpc is known)
    n_chan: 1              # int >= 1
    n_avg: 4               # int >= 1
    nfpc: auto             # 'auto' | int >= 1 (inferred from header / BL presets)
    dc_bin: auto           # 'auto' | int >= 0 (auto: nfpc // 2, checked if foff > 0)
  sk_flag:
    enabled: true          # bool (requires n_time >= 2)
    n_sigma: null          # float > 0 | null (overrides upper & lower when set)
    n_sigma_upper: 10.0    # float > 0
    n_sigma_lower: 10.0    # float > 0
    flag_upper: true       # bool
    flag_lower: true       # bool
    pad_mask: true         # bool
  normalize: true          # bool
  bandpass:
    method: moving_median  # 'moving_median' | 'moving_average' | 'poly' | null
    n_points: 10000        # int >= 1 (window_size = ceil(n_points / n_time))
    window_size: auto      # 'auto' | int >= 3 (auto: from n_points)
    poly_order: 0          # int >= 0 (used when method is 'poly')
    n_iter: 3              # int >= 0 (moving_average sigma-clipping passes)
    clip_sigma: 5.0        # float > 0 (moving_average clipping threshold)
  noise_model: mad         # 'mad' | 'std'
  blank_edges:
    n_chan: 32             # int >= 0 (0 disables)
    mode: coarse           # 'coarse' | 'gulp'
    nfpc: auto             # 'auto' | int >= 1 (inferred for mode 'coarse')
  blank_extrema:
    enabled: false         # bool
    threshold: null        # float > 0 | null (required when enabled: true)
    do_neg: false          # bool
  block_sk:
    enabled: false         # bool (requires normalize: true)
    n_chan_subband: 8192   # int >= 1
    n_dilate: 3            # int >= 0
    z_det: 5.0             # float > 0
dedoppler:
  kernel: ddsk             # 'ddsk' | 'dedoppler'
  max_dd: 10.0             # float (Hz/s; >= 0 when min_dd is 'auto')
  min_dd: auto             # 'auto' | float (Hz/s; auto -> -|max_dd|; <= max_dd)
  apply_smearing_corr: true
  plan: stepped            # 'stepped' | 'optimal'
hitsearch:
  threshold: 20.0          # float > 0 (S/N)
  min_fdistance: auto      # 'auto' | int >= 0 (channels; auto -> calc_ndrift(max_dd))
pipeline:
  gulp_size: auto          # 'auto' | int >= 1
  n_overlap: auto          # 'auto' | int >= 0
  n_boxcar: 1              # int >= 1 (widths 2^0 .. 2^(n_boxcar - 1))
  merge_boxcar_trials: true
  iterative_blanking:
    enabled: true          # bool
    max_iter: 4            # int >= 1
    padding: 8             # int >= 0 (channels)
screening:
  enabled: false           # bool
  rules: null              # 'gbt_seticore2' | 'multibeam' | path | dict | list | null
  telescope: auto          # 'auto' | str | int (auto: file header)
  drop: false              # bool
  reject_nan: true         # bool
output:
  barycentric: true        # bool (.dat Corrected_Frequency)
  telescope: auto          # 'auto' | str | int (auto: file header)
  stamps:
    padding: 40            # int >= 0 (channels)
    normalized: false      # bool
```

## Validation and schema

Run [`hyperseti_check_config`](cli.md#hyperseti_check_config) on a config file to validate it and see the
filled-in defaults from the command line. `hyperseti_check_config --template` writes a commented starter
config, and `--explain KEY` describes one option or step.

`hyperseti.config.validate_config(cfg)` checks a canonical config against `hyperseti/config_schema.yml`
(schema version 2):

* rejects unknown sections or keys;
* checks exact types (`bool` is not accepted where `int`/`number` is expected), allowed enum strings, the
  literal `auto` where a key takes it, and numeric bounds (`min` / `gt`);
* checks cross-field rules:
  * `preprocess.blank_extrema.threshold` is required when `enabled: true`;
  * `dedoppler.max_dd >= 0` when `dedoppler.min_dd` is `auto`;
  * `dedoppler.min_dd <= dedoppler.max_dd` when both are set;
  * `screening.rules` is required when `screening.enabled: true`.

When `find_et()` runs, it also resolves observation-dependent defaults (`dc_spike.enabled`, `dc_spike.nfpc`,
`blank_edges.nfpc`, `sk_flag.enabled`/`n_sigma_upper`/`n_sigma_lower`, `bandpass.window_size`,
`dedoppler.min_dd`, `hitsearch.min_fdistance`, `pipeline.gulp_size`, `pipeline.n_overlap`) via
`resolve_runtime_config()`. The resulting full config is stored in `HitBrowser.config`, saved in
`HitDatabase` (`pipeline_config` attribute), and written to `<output>.yaml` when `log_config=True`
(or `findET --log-config`). Configs stored by older versions are migrated when read back
(`HitDatabase.get_obs_config()`).

`hyperseti.config.config_warnings(cfg)` lists settings that have no effect, such as a bandpass option the
chosen bandpass method does not use, or screening rules that need `block_sk` while it is off. They are shown
by `hyperseti_check_config` and logged by `find_et`.

### Method blocks

A step that can use different algorithms has a `method` key and one sub-mapping of options per algorithm,
named after it. Only the selected block (or blocks, when `method` is a list) is used; the others keep their
defaults. In the schema, these blocks are listed under `methods:` beside the step's `fields:`.
`hyperseti_check_config` marks the selected block and folds the others, and warns if an unused block was
changed.

## Setting options from the command line or Python

Any option can be set by its dotted key, after the config file, preset and flag overrides:

```bash
findET obs.h5 --set dedoppler.plan=optimal --set preprocess.sk_flag.n_sigma_upper=8
hyperseti_check_config my_config.yaml --set hitsearch.threshold=15
```

The value is parsed as YAML (`--set screening.rules=[gbt_seticore2, multibeam]`). In Python, pass
`set_values={'dedoppler.plan': 'optimal'}` to `find_et()` or `resolve_config()`. Legacy keys and shorthands
work here too (`--set preprocess.sk_flag=false`).

## Legacy key migration

`merge_config()` (via `migrate_config()`) accepts older flat keys and migrates them with a
`DeprecationWarning`. The simple renames are listed in `hyperseti.config.LEGACY_MOVES`:

| Legacy key | Canonical key |
|---|---|
| `preprocess.bandpass: <str>` | `preprocess.bandpass.method` |
| `preprocess.bandpass_n_points` | `preprocess.bandpass.n_points` |
| `preprocess.bandpass_window` | `preprocess.bandpass.window_size` |
| `preprocess.poly_fit` | `preprocess.bandpass.poly_order` (sets `method: 'poly'` if > 0 and unset) |
| `preprocess.noise` | `preprocess.noise_model` |
| `preprocess.blk_sk` | `preprocess.block_sk` |
| `preprocess.blank_edges.coarse_only` | `preprocess.blank_edges.mode` (`'coarse'` / `'gulp'`) |
| top-level `sk_flag:` | `preprocess.sk_flag` |
| `pipeline.blank_hits` (`n_blank`, `padding`) | `pipeline.iterative_blanking` (`max_iter`, `padding`) |
| `pipeline.n_blank` | `pipeline.iterative_blanking.enabled` / `max_iter` |
| `hitsearch.merge_boxcar_trials` | `pipeline.merge_boxcar_trials` |
| `null` for a value derived from the data | `auto` (no warning) |

## YAML config example

A user YAML file only needs the options it changes:

```yaml
# example.yaml
preprocess:
  block_sk:
    enabled: true
  bandpass:
    method: moving_median
    window_size: 625
dedoppler:
  kernel: ddsk
  max_dd: 4.0
hitsearch:
  threshold: 20
pipeline:
  n_boxcar: 4
  iterative_blanking:
    enabled: true
    max_iter: 4
    padding: 8
screening:
  enabled: true
  rules: gbt_seticore2
```

See [output formats](outputs.md) and [hit screening](screening.md) for details on `output` and `screening`,
and [command-line tools](cli.md) for `findET` overrides.
