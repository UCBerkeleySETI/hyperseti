# Cadence clustering and screening

**cadence event search, HDBSCAN RFI clustering, and rule-based screening**

*Note ID: TN-12 · Published: 17 December 2026 · Prepared with AI assistance (Gemini Neon)*

## 1. Introduction

A single pointing cannot separate a celestial narrowband technosignature from terrestrial radio frequency interference (RFI) entering telescope sidelobes. Alternating between a target (ON) and offset reference fields (OFF) in a cadence such as `ABACAD` breaks this degeneracy, provided the matching logic neither misses accelerating signals nor false-vetoes genuine tracks when unrelated OFF interference crosses the same frequency channel. This note records the design of `hyperseti`'s two cadence filters (`SeticoreEventSearch` and `HDBSCANEventSearch`) and its single-scan rule-based screening framework (`hyperseti/processing/screening/screen.py`). It is intended for `hyperseti` developers and survey analysts configuring cadence pipelines.

## 2. Trajectory matching versus midpoint HDBSCAN clustering

`hyperseti` provides two complementary cadence algorithms under `find_et_cadence`, both operating on `find_et` hit tables after verifying common `foff` and `tsamp` across scans and rejecting stationary zero-drift ON hits by default (`remove_zero_drift=True`).

The `'seticore'` method (`SeticoreEventSearch`) reproduces the classical `seticore`/`seticore2` interval veto, extended to project scans with differing `fch1` onto a shared channel grid and to isolate beams (`beam_idx`). Each scan-0 ON hit $(f_0, \dot{f}_0)$ is extrapolated linearly to later ON scan start times within a tolerance $w(t_s) = \text{wiggle\_on} + \lceil |t_s - t_0|\,\text{drift\_tol} / |\Delta f| \rceil$. An event survives only if every ON scan has exactly one matching hit and every OFF scan has zero hits overlapping the widened channel envelope $[\text{lo} - \text{wiggle\_off}, \text{hi} + \text{wiggle\_off}]$. Because the OFF veto checks only channel-interval overlap, an unrelated OFF interferer crossing at a different drift rate vetoes a valid ON track, and non-local RFI combs whose OFF teeth fall below threshold escape rejection.

The `'hdbscan'` method (`HDBSCANEventSearch`, `hyperseti/cadence_cluster.py`) addresses both weaknesses in four stages:

1. Stage 0 ($O(N \log N)$ pre-filtering): projects all hits to the cadence midpoint $t_{\text{cad,mid}}$, prunes zero-drift hits and ON groups spanning fewer than `min_on_scans` scans, and applies a fast sorted-sweep OFF pre-veto before clustering.
2. Stage 1 (midpoint-frequency track clustering): represents each hit at its own scan midpoint $(t_i, f_i)$ and compares pairs at their shared midpoint $t_m = \frac{1}{2}(t_1 + t_2)$ via

   $$\Delta f_{\text{mid}} = (f_2 - f_1) - \frac{1}{2}(\dot{f}_1 + \dot{f}_2)(t_2 - t_1).$$

   For a signal with constant acceleration $f(t) = f_0 + \dot{f}_0 t + \frac{1}{2}\ddot{f} t^2$, the average drift over each scan equals the instantaneous drift at its midpoint, so $\Delta f_{\text{mid}} = 0$ identically. Pairwise track distance combines $\Delta f_{\text{mid}}$, drift difference, and stabilized spectral kurtosis $\log(1 + \max(\text{SK}, 0))$ in quadrature. Hits are partitioned into frequency blocks (dense precomputed HDBSCAN up to 3000 hits, Euclidean projected HDBSCAN above) and split into connected components under `max_distance` so transitive chaining cannot merge unrelated tracks.
3. Stage 2 (frequency comb detection): `find_frequency_combs` links tracks sharing drift rate and spectral kurtosis onto regular lattices $f(k) = f_0 + k s$ via ordinary least-squares fitting and outlier rejection. Any comb containing at least one OFF-contaminated track vetoes all its teeth as `comb_rfi`, while purely ON-only multi-tone signals (such as Voyager 1's carrier and sidebands) are preserved unless `max_on_only_comb_size` is set.
4. Stage 3 (non-local property clustering): `cluster_track_properties_hdbscan` ignores frequency altogether and clusters tracks in `(drift_rate, log1p(SK))` space (plus optional extra features), vetoing ON tracks that fall inside clusters containing at least `property_min_off_tracks` (default 2) OFF tracks as `property_rfi`.

| Aspect | `seticore` | `hdbscan` |
| :--- | :--- | :--- |
| Trajectory comparison | Forward extrapolation from scan 0 | Symmetric pairwise midpoint ($\Delta f_{\text{mid}} = 0$ for constant $\ddot{f}$) |
| Crossing OFF interferer | False-vetoes ON track on channel overlap | Forms a separate track; no false veto |
| Multi-beam isolation | Built in per `beam_idx` | Requires `beam_idx` in clustering features |
| Spectral kurtosis and combs | Not used | Used across track, comb, and property stages |
| Diagnostics | Surviving events only | `label_hits()` annotates every hit with `rfi_reason` |

*Table 1. Design comparison of `hyperseti`'s two cadence event-search algorithms.*

## 3. Single-scan rule-based screening

Complementing cadence filtering, `hyperseti/processing/screening/screen.py` evaluates declarative YAML rule sets (such as the bundled `gbt_seticore2` ruleset) on individual hit tables, tagging each hit with `screen_pass` and `screen_flags`. Rules combine frequency-band exclusions, drift-rate bounds, spectral-kurtosis limits (`hit_sk`, `blk_sk`), and optional `multibeam_coincidence` checks (`mb_n_beams`, `mb_snr_contrast`) without discarding rows from the underlying database.

## 4. Limitations

Cadence matching degrades when the `stepped` dedoppler plan is used at high drift rates, because coarser drift steps shift extrapolated frequencies beyond matching tolerances; surveys relying on cadence filtering should use `plan: optimal` or widen `drift_tol`. In addition, Stage 3 property clustering assumes OFF scans sample the same RFI population as ON scans; sporadic single-scan bursts appearing only in ON scans still require visual or cross-observation vetting.

## Disclosure

This technical note was prepared with AI assistance using Gemini Neon under human direction, drawing on `hyperseti` commits `647a0f7`, `2be70a1`, `46cf01a`, and `docs/pipeline/cadence_filtering.md`.
