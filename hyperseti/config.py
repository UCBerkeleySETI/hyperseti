""" Pipeline configuration defaults

Every search option has one default, defined here. A user config only needs the keys it
changes: merge_config() fills in the rest. To turn a default-on step off, set it to False
(e.g. ``{'preprocess': {'sk_flag': False}}``).

The defaults aim to give a calibrated, low-false-positive narrowband search on Breakthrough
Listen-style filterbank data without tuning:

* normalisation to S/N is on, with spectral kurtosis flagging of the statistics, and the
  bandpass is flattened with a robust moving average. Without flattening, the PFB roll-off
  at coarse-channel edges produces hundreds of false hits per coarse channel (Voyager 1:
  ~450 at S/N >= 10). The moving average can remove broadband signals of similar width to
  its window, which does not matter for a narrowband search.
* the DC spike at the centre of each coarse channel is replaced when the channelisation is
  known (``'auto'``), and silently skipped when it is not. 32 channels at each coarse-channel
  edge are blanked.
* the DDSK kernel is used, so every hit carries a drift-path spectral kurtosis for RFI
  screening, with a detection threshold of S/N 20 and four passes of hit blanking.
* gulps overlap by enough channels for any signal within ``max_dd`` to lie wholly inside
  one gulp (``n_overlap: 'auto'``), and each hit is kept only by the gulp that owns the
  midpoint of its drift path, so no signal is lost or duplicated at gulp edges.
"""
from copy import deepcopy

DEFAULT_CONFIG = {
    'preprocess': {
        'dc_spike': 'auto',              # True / False / 'auto' (only when nfpc is known), or dict of options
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
    'sk_flag': {},                       # Options for kurtosis.sk_flag
    'dedoppler': {
        'kernel': 'ddsk',                # 'dedoppler' or 'ddsk'
        'max_dd': 10.0,                  # Hz/s
        'min_dd': None,                  # Hz/s (default -max_dd)
        'apply_smearing_corr': True,     # Recover S/N lost to drift within a time sample
        'plan': 'stepped',               # 'stepped' or 'optimal'
    },
    'hitsearch': {
        'threshold': 20.0,
        'min_fdistance': None,           # None: channels spanned at max_dd
    },
    'pipeline': {
        'n_boxcar': 1,                   # Boxcar trials of width 2**0 .. 2**(n_boxcar - 1)
        'n_blank': 1,                    # Iterative blanking passes
        'merge_boxcar_trials': True,
        'blank_hits': {'n_blank': 4, 'padding': 16},   # Iterative hit blanking, or None
        'n_overlap': 'auto',             # Gulp overlap in channels, or 'auto'
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a deep copy of base with override merged in, recursing into nested dicts."""
    out = deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict) and out.get(key) is not None:
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = deepcopy(val)
    return out


# Named presets, as changes to DEFAULT_CONFIG (which is the 'standard' preset)
PRESET_CHANGES = {
    'standard': {},
    # Multi-scan cadences: broadband flagging and the exact drift grid
    'cadence': {
        'preprocess': {'blk_sk': True},
        'dedoppler': {'plan': 'optimal'},
    },
    # GBT cadences: as 'cadence', plus seticore-style RFI screening rules
    'gbt': {
        'preprocess': {'blk_sk': True},
        'dedoppler': {'plan': 'optimal'},
        'screening': {'rules': 'gbt_seticore2', 'drop': False},
    },
    # Signals wider than a channel: boxcar trials up to 512 channels
    'wideband': {
        'pipeline': {'n_boxcar': 10},
    },
}


def merge_config(config: dict | None = None) -> dict:
    """Return a full pipeline config: DEFAULT_CONFIG overridden by config.

    A config that sets ``preprocess.poly_fit > 0`` without naming a bandpass method keeps
    its polynomial bandpass (older configs selected it that way). The input is not modified.

    Args:
        config (dict): Partial pipeline config. Nested dicts are merged key by key; any
            other value (including False or None) replaces the default. None or ``{}``
            gives DEFAULT_CONFIG.

    Returns:
        dict: New, fully populated config dictionary.
    """
    config = config or {}
    merged = _deep_merge(DEFAULT_CONFIG, config)
    pp_user = config.get('preprocess', {}) or {}
    if pp_user.get('poly_fit', 0) and 'bandpass' not in pp_user:
        merged['preprocess']['bandpass'] = 'poly'
    return merged


def max_boxcar(config: dict) -> int:
    """Widest boxcar trial (channels) for a merged config.

    Args:
        config (dict): Pipeline config; reads ``pipeline.n_boxcar`` (missing or falsy
            means 1).

    Returns:
        int: Widest boxcar width in channels, ``2 ** (n_boxcar - 1)``.
    """
    n_boxcar = config.get('pipeline', {}).get('n_boxcar', 1) or 1
    return int(2 ** (int(n_boxcar) - 1))


def preset_config(name: str) -> dict:
    """Full config for a named preset (see PRESET_CHANGES).

    Args:
        name (str): Preset name, a key of PRESET_CHANGES (``'standard'``, ``'cadence'``,
            ``'gbt'``, ``'wideband'``).

    Returns:
        dict: New config dictionary: DEFAULT_CONFIG with the preset's changes merged in.

    Raises:
        ValueError: If ``name`` is not a known preset.
    """
    if name not in PRESET_CHANGES:
        raise ValueError(f"Unknown preset '{name}'. Available presets: {sorted(PRESET_CHANGES)}")
    return _deep_merge(DEFAULT_CONFIG, PRESET_CHANGES[name])
