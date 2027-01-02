"""Default config and presets

The defaults aim to give a calibrated, low-false-positive narrowband search on Breakthrough
Listen-style filterbank data without tuning:

* normalisation to S/N is on, with spectral kurtosis flagging of the statistics, MAD noise
  estimation (``normalize.method: 'mad'``), and the bandpass is flattened with a robust
  moving median (``normalize.bandpass.method: 'moving_median'``). Without flattening, the PFB roll-off at
  coarse-channel edges produces hundreds of false hits per coarse channel (Voyager 1:
  ~450 at S/N >= 10). The moving median can remove broadband signals of similar width to
  its window, which does not matter for a narrowband search.
* the DC spike at the centre of each coarse channel is replaced when the channelisation is
  known (``enabled: 'auto'``), and silently skipped when it is not. 32 channels at each
  coarse-channel edge are preflagged.
* the jetsum kernel is used, so every hit carries a drift-path spectral kurtosis for RFI
  screening, with a detection threshold of S/N 20 and up to four passes of iterative
  blanking with 8 channels of padding.
* gulps overlap by enough channels for any signal within ``max_dd`` to lie wholly inside
  one gulp (``n_overlap: 'auto'``), and each hit is kept only by the gulp that owns the
  midpoint of its drift path, so no signal is lost or duplicated at gulp edges.
"""
from __future__ import annotations

from copy import deepcopy

DEFAULT_CONFIG: dict = {
    'pipeline': {
        'gulp_size': 'auto',             # Channels per gulp, or 'auto'
        'n_overlap': 'auto',             # Gulp overlap in channels, or 'auto'
    },
    'observation': {
        'telescope': 'auto',             # 'auto': file header telescope_id
        'nfpc': 'auto',                  # 'auto': from the header or BL channelisations
    },
    'preprocess': {                      # Steps in the order they run
        'preflag': {
            'enabled': True,
            'edges': {
                'n_chan': 32,            # Channels flagged at each edge (0: none)
                'mode': 'coarse',        # 'coarse' or 'gulp'
            },
            'file': None,                # Flag file(s): bundled name or path (YAML / CSV)
            'ranges': [],                # Inline [{f_lo: MHz, f_hi: MHz, name: str}]
        },
        'dc_spike': {
            'enabled': 'auto',           # 'auto' / True / False
            'n_chan': 'auto',            # 'auto': measure leakage via signal_extent, or int >= 1
            'padding': 2,                # Extra channels on each side when n_chan is 'auto'
            'n_avg': 4,
            'dc_bin': 'auto',            # 'auto': nfpc // 2
        },
        'flagging': {
            'enabled': True,             # Channels excluded from the noise statistics
            'method': 'sk',              # A method name, or a list of them
            'padding': 1,                # Channels added each side of a flag
            'action': 'mask',
            'max_flag_frac': 0.6,        # Skip gulp / drop hits with flag_frac > this (None: disable)
            'sk': {
                'n_sigma_upper': 10.0,
                'n_sigma_lower': 10.0,
                'flag_upper': True,
                'flag_lower': True,
            },
            'iqrm': {
                'statistic': 'sk',       # Per-channel statistic: 'sk' or 'cv'
                'radius': 'auto',        # Largest lag in channels ('auto': n_chan // 10)
                'threshold': 3.0,        # Outlier threshold, Gaussian sigma (IQR / 1.349)
            },
            'sumthreshold': {
                'axes': 'frequency',     # 'frequency', 'time' or 'both'
                'threshold': 6.0,        # chi_1, robust sigma
                'rho': 1.5,              # chi_M = threshold / rho ** log2(M)
                'window_sizes': [1, 2, 4, 8, 16, 32],
                'window_size': 'auto',   # Bandpass window, channels ('auto': ceil(10000 / n_time))
                'max_frac_chan': 0.5,    # Flag a channel above this fraction of flagged samples
            },
        },
        'normalize': {
            'enabled': True,             # Convert to S/N units
            'method': 'mad',             # 'mad' or 'std'
            'noise_cap': 1.1,            # Largest noise scale, relative to the quiet parts of the gulp (None: no limit)
            'bandpass': {
                'enabled': True,         # False: constant level
                'method': 'moving_median',
                'moving_median': {
                    'n_points': 10000,
                    'window_size': 'auto',   # 'auto': ceil(n_points / n_time)
                },
                'moving_average': {
                    'n_points': 10000,
                    'window_size': 'auto',
                    'n_iter': 3,             # Sigma-clipping passes
                    'clip_sigma': 5.0,
                },
                'poly': {
                    'order': 0,
                },
            },
        },
        'blank_extrema': {
            'enabled': False,
            'threshold': None,           # S/N threshold (required when enabled: True)
            'do_neg': False,
        },
        'block_sk': {
            'enabled': False,            # Block SK / broadband detection columns
            'n_chan_subband': 8192,
            'n_dilate': 3,
            'z_det': 5.0,
        },
    },
    'dedoppler': {
        'kernel': 'jetsum',              # 'jetsum', 'ddsk' or 'dedoppler'
        'max_dd': 10.0,                  # Hz/s
        'min_dd': 'auto',                # Hz/s ('auto': -|max_dd|)
        'plan': 'auto',                  # 'auto', 'hybrid', 'stepped' or 'optimal'
        'apply_smearing_corr': True,     # Recover S/N lost to drift within a time sample
        'smearing_width': 'next',        # Channels summed for it: 'next' or 'nearest' (not used by 'jetsum')
        'boxcar_search': {
            'enabled': False,            # Mostly superseded by apply_smearing_corr
            'n_trials': 10,              # Widths 2**0 .. 2**(n_trials - 1)
        },
        'jetsum': {                      # Used by kernel 'jetsum' only
            'smearing': 'exact',         # 'exact' or 'boxcar' (channels crossed, rounded down)
            'planner': 'estimate',       # 'estimate', 'measure' or 'patient'
            'lorentzian': {
                'enabled': False,        # Broadened drifting signals (bliss-broadened-signals bank)
                'widths': [1, 3, 8, 20, 50, 120],
                'width_tol': 0.03,
            },
        },
    },
    'hitsearch': {
        'threshold': 20.0,
        'min_fdistance': 'auto',         # Channels ('auto': 1.25 * channels spanned at max_dd)
        'merge_duplicates': True,
        'iterative_blanking': {
            'enabled': True,
            'max_iter': 16,              # Most gulps stop earlier, when a round finds nothing new
            'padding': 8,
        },
        'comb_blanking': {
            'enabled': True,
            'min_cluster_hits': 4,
            'drift_tol_steps': 1,
            'padding': 3,
            'max_tooth_extent': 48,
            'max_blank_frac': 0.35,
            'sk_gate': 4.0,
            'z_mod_gate': 3.0,
            'max_pack_gap_hz': 5000.0,
            'min_pack_coherence': 0.4,
        },
    },
    'classification': {
        'enabled': True,
        'catalogs': 'satellites',        # Bundled name, YAML/CSV path, dict, list, or None
        'drift_tol': 0.05,               # Hz/s tolerance for component grouping
        'comb_gap_mhz': 1.0,             # Max gap (MHz) for cross-gulp comb stitching
        'sparse_gap_khz': 50.0,          # Max separation (kHz) for sparse multi-tone groups
        'spacing_tol_hz': 15.0,          # Spacing tolerance (Hz) for cross-gulp comb stitching
    },
    'screening': {
        'enabled': False,
        'rules': None,                   # Bundled name, YAML path, dict, or list
        'drop': False,
        'reject_nan': True,
    },
    'output': {
        'rest_frame': 'barycentric',     # 'barycentric', 'lsrk' or 'topocentric'
        'stamps': {
            'enabled': False,            # Also write <stem>.stamps.h5
            'padding': 40,
            'normalized': False,
        },
        'hit_database': {
            'overwrite_obs': True,
        },
    },
}


# Named presets, as changes to DEFAULT_CONFIG (which is the 'standard' preset)
PRESET_CHANGES: dict[str, dict] = {
    'standard': {},
    # Multi-scan cadences: broadband flagging and the exact drift grid
    'cadence': {
        'preprocess': {'block_sk': {'enabled': True}},
        'dedoppler': {'plan': 'optimal'},
    },
    # GBT cadences: as 'cadence', plus seticore-style RFI screening rules
    'gbt': {
        'preprocess': {'block_sk': {'enabled': True}},
        'dedoppler': {'plan': 'optimal'},
        'screening': {'enabled': True, 'rules': 'gbt_seticore2', 'drop': False},
    },
    # Signals wider than a channel: boxcar trials up to 512 channels
    'wideband': {
        'dedoppler': {'boxcar_search': {'enabled': True, 'n_trials': 10}},
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a deep copy of base with override merged in, recursing into nested dicts."""
    out = deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = deepcopy(val)
    return out


def preset_config(name: str) -> dict:
    """Full config for a named preset (see PRESET_CHANGES).

    Args:
        name (str): Preset name, a key of PRESET_CHANGES (``'standard'``, ``'cadence'``,
            ``'gbt'``, ``'wideband'``).

    Returns:
        dict: New canonical config dictionary: DEFAULT_CONFIG with the preset's changes merged in.

    Raises:
        ValueError: If ``name`` is not a known preset.
    """
    if name not in PRESET_CHANGES:
        raise ValueError(f"Unknown preset '{name}'. Available presets: {sorted(PRESET_CHANGES)}")
    return _deep_merge(DEFAULT_CONFIG, PRESET_CHANGES[name])


# Full config for each named preset. 'standard' is DEFAULT_CONFIG.
CONFIG_PRESETS = {name: preset_config(name) for name in PRESET_CHANGES}
