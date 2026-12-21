# Cadence filtering

A single radio observation cannot distinguish a distant narrowband technosignature from local or terrestrial
radio-frequency interference (RFI), because both can produce drifting narrowband hits. A **cadence** breaks
this degeneracy by alternating between the target position (ON) and spatially separated reference fields (OFF),
for example in an `ABACAD` sequence. A genuine celestial signal localized to the target appears only in the ON
scans along a coherent frequency-drift trajectory, whereas RFI entering telescope sidelobes or local electronics
typically appears in the OFF scans as well, or shares RFI-like spectral and kinematic signatures across the band.

Hyperseti provides two cadence filtering algorithms—**seticore-style trajectory matching** and **HDBSCAN
midpoint clustering with comb and property filtering**—which operate on the hit tables produced by `find_et`
across all scans in a cadence. See [Cadence (ON-OFF) search](../usage/cadence.ipynb) for usage instructions and
full parameter tables.

## Spatial and kinematic assumptions

Before comparing hits across scans, `check_cadence` verifies that every scan shares the same channel width
(`foff`) and sampling time (`tsamp`). Two search choices strongly affect cadence filtering:

1. **Drift-rate discretization**: Cadence filters extrapolate or compare hit trajectories across scans spanning
   several minutes. Using the [`optimal` dedoppler plan](dedoppler.md#drift-rate-plans) keeps drift-rate
   quantization at the fine resolution $\Delta\dot{f} = \Delta f / [(N_{\text{time}} - 1) t]$, whereas the `stepped` plan's
   coarser high-drift steps can shift extrapolated frequencies outside matching tolerances.
2. **Stationary (zero-drift) tones**: Signals with zero frequency drift relative to the observer are almost
   always terrestrial or instrumental RFI (such as local oscillator leakage or unshifted carriers), because
   Earth's rotation induces a nonzero Doppler acceleration—and therefore nonzero drift rate—on distant sky
   targets. Both cadence methods drop zero-drift ON hits by default (`remove_zero_drift=True`).

## Seticore trajectory matching and interval veto

The `'seticore'` method (`SeticoreEventSearch`) implements the classical ON-OFF filter from `seticore` /
`seticore2` (`find_events.cpp`), extended to operate on a common frequency grid and isolate beams in
multi-beam data (`beam_idx`).

### 1. Grid projection

Each scan's hits are projected onto the first scan's channel grid so that scans need not start at the exact
same `fch1`:

$$i_0 = \text{round}\!\left(\frac{f_{\text{start}} - f_{\text{ch1},0}}{\Delta f}\right), \qquad i_1 = \text{round}\!\left(\frac{f_{\text{end}} - f_{\text{ch1},0}}{\Delta f}\right)$$

where $f_{\text{end}} = f_{\text{start}} + \dot{f} \cdot t_{\text{dur}}$ (with $\dot{f}$ converted to MHz/s) and
$\Delta f$ is the channel width (`foff`). Each hit therefore spans the integer channel interval
$[\min(i_0, i_1), \max(i_0, i_1)]$.

### 2. Forward ON-scan extrapolation

Starting from each candidate hit $(f_0, \dot{f}_0)$ in the first ON scan (which must be scan 0), the algorithm
extrapolates its linear trajectory to the start time $t_s$ of every ON scan:

$$f_{\text{exp}}(t_s) = f_0 + \dot{f}_0 (t_s - t_0)$$

converting $f_{\text{exp}}$ to expected channel index $i_{\text{exp}}$. An ON scan matches if and only if
**exactly one** hit (with the same `beam_idx`, when present) starts within a channel half-width:

$$w(t_s) = \text{wiggle\_on} + \left\lceil \frac{|t_s - t_0| \cdot \text{drift\_tol}}{|\Delta f_{\text{Hz}}|} \right\rceil$$

and optionally satisfies $|\dot{f} - \dot{f}_0| \le \text{max\_drift\_diff}$. With the default
`drift_tol = 0`, the tolerance stays fixed at `wiggle_on` channels (matching `seticore`); increasing `drift_tol`
widens the window linearly with elapsed time to accommodate drift-rate measurement error or slowly accelerating
signals.

### 3. Drift-interval bounding and OFF veto

From the matched ON hits, the algorithm takes the full channel envelope covered by their drift paths,

$$\text{lo} = \min_{\text{ON}} \min(i_0, i_1), \qquad \text{hi} = \max_{\text{ON}} \max(i_0, i_1)$$

and widens it by `wiggle_off` channels on either side to $[\text{lo} - \text{wiggle\_off}, \text{hi} + \text{wiggle\_off}]$.
Using a sorted interval index (`_ScanChannelIndex`), it counts how many hits in each scan have a drift interval
overlapping that widened band. The candidate is accepted as an event only if every ON scan has count 1 and every
OFF scan has count 0.

### Limitations of box-overlap vetoing

Because the OFF veto tests only channel-interval overlap regardless of drift rate or signal morphology:

* **Crossing RFI causes false negatives**: An OFF-scan interferer drifting across $[\text{lo} - \text{wiggle\_off}, \text{hi} + \text{wiggle\_off}]$ at a completely different drift rate vetoes a genuine ON track.
* **Non-local RFI structures are missed**: A drifting frequency comb or an ensemble of RFI signals sharing a common drift rate and spectral kurtosis can evade detection if one tooth or burst happens to fall below the OFF-scan threshold.

## HDBSCAN clustering and multi-stage RFI filtering

The `'hdbscan'` method (`HDBSCANEventSearch`) addresses these limitations with a four-stage pipeline: fast
kinematic pre-filtering, midpoint-frequency track clustering with HDBSCAN, frequency comb detection, and
non-local signal-property clustering.

### Stage 0: $O(N \log N)$ pre-filtering

Real surveys can produce tens or hundreds of thousands of hits per cadence, making dense all-pairs clustering
expensive. When `prefilter=True` (the default), `prefilter_candidates` projects every hit to the cadence
midpoint $t_{\text{cad,mid}} = \frac{1}{2}(t_{\min} + t_{\max})$,

$$f_{\text{cad,mid}} = f_{\text{mid}} + \dot{f}(t_{\text{cad,mid}} - t_{\text{mid}})$$

and uses sorted 1D frequency sweeps to eliminate obvious non-candidates before HDBSCAN runs:

1. **Zero-drift pruning**: Marks ON hits with $|\dot{f}| \le \text{zero\_drift\_tol}$ as `zero_drift`.
2. **ON-scan support pruning**: Splits active ON hits into frequency blocks separated by gaps wider than the
   maximum kinematic matching reach and removes groups whose connected components under `max_distance` span
   fewer than `min_on_scans` distinct ON scans.
3. **Direct OFF-match pre-veto**: Sweeps sorted OFF hits near each surviving ON candidate; if any OFF hit lies
   within normalized track distance `pre_off_distance`, the ON hit is vetoed as `off_match`, the veto is
   propagated across tightly linked ON neighbors ($\le \text{pre\_off\_distance}$), and ON-scan support is
   re-checked.
4. **Block window selection**: Passes only surviving ON candidates and OFF hits within the HDBSCAN block window
   $w_{\text{block}}$ into Stage 1. If no ON track survives Stage 1, Stages 2 and 3 exit immediately; otherwise,
   remaining drift-relevant OFF hits outside the Stage 1 subset are grouped into tracks (`fast_group_off_tracks`)
   so Stages 2 and 3 still see them.

### Stage 1: Midpoint-frequency track clustering

Rather than extrapolating from scan 0 to every later scan, `HDBSCANEventSearch` represents each hit $i$ at its
own scan midpoint:

$$t_i = t_{\text{start}, i} + \frac{1}{2} t_{\text{dur}, i}, \qquad f_i = f_{\text{start}, i} + \frac{1}{2} \dot{f}_i t_{\text{dur}, i}$$

Two hits $(1, 2)$ are compared at their shared **time midpoint** $t_m = \frac{1}{2}(t_1 + t_2)$ via
`midpoint_frequency_diff`:

$$\Delta f_{\text{mid}} = (f_2 - f_1) - \frac{1}{2}(\dot{f}_1 + \dot{f}_2)(t_2 - t_1)$$

Comparing trajectories at the pairwise midpoint has an important mathematical property for **accelerating
signals** ($f(t) = f_0 + \dot{f}_0 t + \frac{1}{2}\ddot{f} t^2$, such as an orbiting spacecraft). Because the
average drift rate over a scan equals the instantaneous drift at the scan midpoint, $\dot{f}_i = \dot{f}_0 + \ddot{f} t_i$,
the quadratic displacement satisfies:

$$f(t_2) - f(t_1) = \dot{f}_0(t_2 - t_1) + \frac{1}{2}\ddot{f}(t_2^2 - t_1^2) = \frac{1}{2}(\dot{f}_1 + \dot{f}_2)(t_2 - t_1)$$

Hence $\Delta f_{\text{mid}} = 0$ **identically** for both constant-drift and constant-acceleration signals, and
$|\Delta f_{\text{mid}}|$ is symmetric under exchanging hits 1 and 2.

#### Normalized pairwise track distance

For each pair $(i, j)$ separated by $\Delta t = t_j - t_i$, `pairwise_track_distance` combines midpoint
frequency discrepancy, drift-rate discrepancy, and optional signal-property differences in quadrature:

$$D_{ij}^2 = \left(\frac{\Delta f_{\text{mid}}}{\sigma_f}\right)^2 + \left(\frac{\dot{f}_j - \dot{f}_i}{\sigma_d}\right)^2 + \sum_k \left(\frac{p_{j,k} - p_{i,k}}{\sigma_{p,k}}\right)^2$$

with time-dependent scales:

$$\sigma_f = \sqrt{\text{freq\_tol\_hz}^2 + (\text{drift\_tol} \cdot |\Delta t|)^2}, \qquad \sigma_d = \sqrt{\text{drift\_tol}^2 + (\text{accel\_tol} \cdot |\Delta t|)^2}$$

By default (`sk_col='auto'`), the property axis uses stabilized spectral kurtosis $\log(1 + \max(\text{SK}, 0))$
(from `ddsk` if present, otherwise `hit_sk`), normalized by `ddsk_tol`, plus any user-supplied `extra_features`.
Non-finite feature pairs contribute 0 on that axis.

#### Block-partitioned HDBSCAN

To avoid building an $N \times N$ matrix across the entire band, `cluster_tracks_hdbscan` sorts hits by
$f_{\text{cad,mid}}$ and splits them at gaps larger than $w_{\text{block}}$. Blocks of up to `max_dense_block`
(3000) hits are clustered with `HDBSCAN(metric='precomputed')` on $D$; larger blocks use Euclidean HDBSCAN in
projected $(f_{\text{cad,mid}} / \sigma_{f,\text{blk}}, \dot{f} / \sigma_{d,\text{blk}}, \dots)$ coordinates. Any
HDBSCAN cluster whose threshold graph $D_{ij} \le \text{max\_distance}$ disconnects into multiple components
is split so transitive chaining cannot merge unrelated signals.

Each cluster and each unclustered singleton is summarized into a **track** (`summarize_tracks`) carrying its
median drift rate, median projected frequency, median transformed SK, and distinct ON/OFF scan counts. A
crossing OFF signal with a different drift rate or SK forms a separate track and does not false-veto a
genuine ON track.

### Stage 2: Frequency comb detection

Electronic interference from clocks, switching power supplies, and digital harmonics frequently appears as a
**frequency comb**: a family of narrowband tracks sharing a common drift rate and lying on a linear lattice
$f(k) = f_0 + k \cdot s$ with fundamental spacing $s$. Even when an OFF scan misses individual teeth, other
teeth in the comb often appear in OFF scans.

`find_frequency_combs` detects combs across track summaries:

1. **Pairwise candidate edges**: Finds pairs of tracks with matching drift rates
   ($|\Delta \dot{f}| \le \text{comb\_drift\_tol} + \text{accel\_tol} \cdot |\Delta t|$), matching transformed SK
   (within `comb_ddsk_tol`), and midpoint separation between `comb_min_spacing_hz - comb_tol_hz` and
   `comb_max_gap * comb_max_spacing_hz + comb_tol_hz`.
2. **Fundamental spacing discovery**: Clusters pair separations in $[\text{comb\_min\_spacing\_hz}, \text{comb\_max\_spacing\_hz}]$
   (accepting spacings supported by $\ge 2$ pairs, or a fundamental + harmonic pair when `comb_max_gap >= 2`),
   augmented by any explicit `comb_spacings_hz`.
3. **Lattice refinement and gap splitting**: For each candidate spacing $s$, builds connected components of edges
   consistent with integer multiples $k \cdot s$ ($1 \le k \le \text{comb\_max\_gap}$), fits $(f_0, s)$ by
   ordinary least squares, rejects outlier tracks beyond the drift-adjusted frequency tolerance, refits on
   inliers, and splits into sub-combs wherever consecutive occupied teeth are separated by more than
   `comb_max_gap`.
4. **Greedy assignment and OFF veto**: Ranks valid combs (at least `comb_min_size` distinct teeth) by member
   count, breaking ties toward smaller $s$, and claims tracks greedily.

Any comb containing at least one OFF-contaminated track vetoes **all** member tracks—including ON-only
teeth—as `comb_rfi`. Purely ON-only multi-tone signals (such as a spacecraft carrier and its two modulation
sidebands) are preserved unless `max_on_only_comb_size` is explicitly configured.

### Stage 3: Non-local signal property clustering

An interference source may hop in frequency across scans or produce sporadic narrowband bursts across the band
while retaining a characteristic signature in drift rate, spectral kurtosis, or hit morphology. Stage 3
(`cluster_track_properties_hdbscan`) ignores frequency altogether and clusters active tracks in normalized
signal-property space—by default `(drift_rate / drift_tol, log1p(SK) / ddsk_tol)` plus any `extra_features`
(or explicit `property_features`).

When pre-filtering is active, clustering is anchored to tracks within $\max(3 \cdot \text{property\_max\_distance}, 5.0)$
of at least one surviving ON track. Clusters are refined by Euclidean radius connected components at
`property_max_distance`. Any property cluster containing at least `property_min_off_tracks` (default 2)
OFF-contaminated tracks vetoes all ON tracks in that cluster as `property_rfi`.

### Final labeling and event extraction

Every hit receives a diagnostic status (`rfi_reason`) in precedence order:

1. `off_scan`: hit belongs to an OFF scan.
2. `zero_drift`: ON hit with $|\dot{f}| \le \text{zero\_drift\_tol}$.
3. `off_match`: hit belongs to an OFF-contaminated track or matched an OFF hit in the pre-filter.
4. `comb_rfi`: hit belongs to an OFF-contaminated frequency comb (or oversized ON-only comb).
5. `property_rfi`: hit belongs to an OFF-contaminated property cluster.
6. `too_many_on_hits`: hit belongs to a track exceeding `max_hits_per_on_scan`.

Remaining clean ON tracks spanning at least `min_on_scans` distinct ON scans (and belonging to an HDBSCAN cluster
when `min_on_scans >= 2`) are output as events, keeping the highest-S/N hit per `(event_id, scan_idx)`.

## Choosing between methods

| Aspect | `seticore` | `hdbscan` |
|---|---|---|
| Trajectory comparison | Forward extrapolation from scan 0 to scan start times | Symmetric pairwise comparison at time midpoints |
| Accelerating signals ($\ddot{f} \neq 0$) | Needs larger `drift_tol` / `wiggle_on` | Zero midpoint bias for constant $\ddot{f}$ |
| Crossing OFF hits (different drift / SK) | Vetoes ON track if drift paths overlap in channel window | Separated into distinct tracks; no false veto |
| Multi-beam isolation | Isolates ON matches and OFF vetoes per `beam_idx` | Clusters across all hits unless `beam_idx` is added to features |
| Spectral kurtosis & extra features | Not used | Used in track clustering, combs, and property clustering |
| Non-local RFI (combs, property clusters) | Not detected | Vetoed via Stage 2 combs and Stage 3 property HDBSCAN |
| Hit-level diagnostics | Returns surviving event rows only | `label_hits()` annotates every hit with cluster, comb, and `rfi_reason` |

For step-by-step usage examples and configuration tables, see [Cadence (ON-OFF) search](../usage/cadence.ipynb) and
[Hit screening](../usage/screening.ipynb).
